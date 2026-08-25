from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations
from typing import TYPE_CHECKING, Any

from newclid.statement import Statement
from newclid.predicates.line_relation_alias import find_triangle_height_witnesses
from newclid.predicates.predicate import Predicate

if TYPE_CHECKING:
    from newclid.algebraic_reasoning.closures.length_closure import (
        LengthClosureContext,
        LengthEquationExtractor,
    )


@dataclass(frozen=True)
class PendingFormulaHint:
    formula_name: str
    priority: int
    goal: str
    numeric_evidence: tuple[str, ...]
    missing_core_predicates: tuple[str, ...]
    side_conditions: tuple[str, ...]
    would_trigger: tuple[str, ...]
    message: str


class PendingFormulaAdvisor:
    MAX_HINTS_PER_TEMPLATE = 2
    MAX_HINTS = 10

    def __init__(self, ctx: "LengthClosureContext", extractor: "LengthEquationExtractor") -> None:
        self.ctx = ctx
        self.extractor = extractor
        self.dep_graph = ctx.dep_graph
        self.goal = ctx.goal
        self.goal_name = self.goal.predicate.NAME
        self.relevant_names = tuple(sorted(ctx.relevant_names, key=Predicate.custom_key))

    def collect(self) -> list[PendingFormulaHint]:
        hints: list[PendingFormulaHint] = []
        if self.goal_name in {"lcompute", "lconst", "l2const"}:
            hints.extend(self._midpoint_length_hints())
            hints.extend(self._angle_bisector_hints())
            hints.extend(self._midline_hints())
            hints.extend(self._pythagorean_hints())
            hints.extend(self._parallel_intercept_hints())
            hints.extend(self._perpendicular_chord_hints())
            hints.extend(self._area_height_hints())
            hints.extend(self._right_triangle_trig_hints())
        if self.goal_name in {"angle3_compute", "sin_compute", "cos_compute", "tan_compute"}:
            hints.extend(self._right_triangle_trig_hints())

        unique: list[PendingFormulaHint] = []
        seen: set[tuple[Any, ...]] = set()
        for hint in sorted(hints, key=lambda item: (item.priority, item.formula_name, item.message)):
            key = self._hint_semantic_key(hint)
            if key in seen:
                continue
            seen.add(key)
            unique.append(hint)
            if len(unique) >= self.MAX_HINTS:
                break
        return unique

    def _goal_text(self) -> str:
        return self.goal.to_str()

    def _seg_key(self, a: str, b: str) -> frozenset[str]:
        return frozenset((a, b))

    def _goal_segment(self) -> frozenset[str] | None:
        if self.goal_name not in {"lcompute", "lconst", "l2const"} or len(self.goal.args) < 2:
            return None
        return self._seg_key(self.goal.args[0].name, self.goal.args[1].name)

    def _angle_goal(self) -> tuple[str, str, str] | None:
        if self.goal_name not in {"angle3_compute", "sin_compute", "cos_compute", "tan_compute"}:
            return None
        if len(self.goal.args) != 3:
            return None
        a, b, c = self.goal.args
        return (a.name, b.name, c.name)

    def _seg_text(self, a: str, b: str) -> str:
        return f"{a.upper()}{b.upper()}"

    def _angle_text(self, a: str, b: str, c: str) -> str:
        return f"∠{a.upper()}{b.upper()}{c.upper()}"

    def _trig_func_text(self, predicate_name: str) -> str:
        return {
            "sinconst": "sin",
            "cosconst": "cos",
            "tanconst": "tan",
        }.get(predicate_name, predicate_name)

    def _trig_value_text(self, value: Any) -> str:
        return str(value)

    def _is_trivial_trig_value(self, predicate_name: str, value: Any) -> bool:
        text = self._trig_value_text(value).replace(" ", "")
        if predicate_name == "tanconst":
            return text in {"0", "0/1"}
        if predicate_name in {"sinconst", "cosconst"}:
            return text in {"0", "0/1", "1", "1/1", "-1", "-1/1"}
        return False

    def _graph_trig_statements(self) -> list[Statement]:
        relevant_set = set(self.relevant_names)
        out: list[Statement] = []
        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME not in {"sinconst", "cosconst", "tanconst"}:
                continue
            if len(stmt.args) != 4:
                continue
            if not {stmt.args[0].name, stmt.args[1].name, stmt.args[2].name}.issubset(relevant_set):
                continue
            out.append(stmt)
        return out

    def _right_triangle_trig_pending_relation(
        self,
        predicate_name: str,
        x: str,
        y: str,
        z: str,
        *,
        right_vertex: str,
    ) -> tuple[str, tuple[frozenset[str], ...], str | None] | None:
        angle_text = self._angle_text(x, y, z)
        trig_text = self._trig_func_text(predicate_name)
        if right_vertex == z:
            if predicate_name == "sinconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(x, z)} / {self._seg_text(y, x)}",
                    (self._seg_key(x, z), self._seg_key(y, x)),
                    f"{self._seg_text(x, z)} = k·{self._seg_text(y, x)}",
                )
            if predicate_name == "cosconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(y, z)} / {self._seg_text(y, x)}",
                    (self._seg_key(y, z), self._seg_key(y, x)),
                    f"{self._seg_text(y, z)} = k·{self._seg_text(y, x)}",
                )
            if predicate_name == "tanconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(x, z)} / {self._seg_text(y, z)}",
                    (self._seg_key(x, z), self._seg_key(y, z)),
                    f"{self._seg_text(x, z)} = k·{self._seg_text(y, z)}",
                )
        if right_vertex == x:
            if predicate_name == "sinconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(x, z)} / {self._seg_text(y, z)}",
                    (self._seg_key(x, z), self._seg_key(y, z)),
                    f"{self._seg_text(x, z)} = k·{self._seg_text(y, z)}",
                )
            if predicate_name == "cosconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(y, x)} / {self._seg_text(y, z)}",
                    (self._seg_key(y, x), self._seg_key(y, z)),
                    f"{self._seg_text(y, x)} = k·{self._seg_text(y, z)}",
                )
            if predicate_name == "tanconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(x, z)} / {self._seg_text(y, x)}",
                    (self._seg_key(x, z), self._seg_key(y, x)),
                    f"{self._seg_text(x, z)} = k·{self._seg_text(y, x)}",
                )
        return None

    def _predicate_text(self, predicate_name: str, *names: str) -> str:
        return " ".join((predicate_name, *[name.upper() for name in names]))

    def _proof_clause(self, missing_core_predicates: tuple[str, ...]) -> str:
        if not missing_core_predicates:
            return ""
        if len(missing_core_predicates) == 1:
            return f"若能证明 {missing_core_predicates[0]}，则"
        return f"若能证明 {' 且 '.join(missing_core_predicates)}，则"

    def _statement_in_graph(self, predicate_name: str, *names: str) -> bool:
        stmt = Statement.from_tokens((predicate_name, *names), self.dep_graph)
        return bool(stmt and stmt in self.dep_graph.hyper_graph)

    def _circle_exists(self, center: str, a: str, b: str) -> bool:
        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME != "circle" or len(stmt.args) < 3:
                continue
            if stmt.args[0].name != center:
                continue
            members = {point.name for point in stmt.args[1:]}
            if {a, b}.issubset(members):
                return True
        return False

    def _find_sconsts(self, shape: str) -> list[Statement]:
        return [
            st
            for st in self.dep_graph.hyper_graph.keys()
            if st.predicate.NAME == "sconst" and st.args[0] == shape
        ]

    def _has_lconst_like(self, a: str, b: str) -> bool:
        target = {a, b}
        for st in self.dep_graph.hyper_graph.keys():
            if st.predicate.NAME not in {"lconst", "l2const"}:
                continue
            if {st.args[0].name, st.args[1].name} == target:
                return True
        return False

    def _visible_height_exists(self, base0: str, base1: str, vertex: str) -> bool:
        base0_pt = self.dep_graph.symbols_graph.name2node.get(base0)
        base1_pt = self.dep_graph.symbols_graph.name2node.get(base1)
        vertex_pt = self.dep_graph.symbols_graph.name2node.get(vertex)
        if base0_pt is None or base1_pt is None or vertex_pt is None:
            return False
        return bool(
            find_triangle_height_witnesses(
                self.dep_graph, base0_pt, base1_pt, vertex_pt
            )
        )

    def _make_hint(
        self,
        *,
        formula_name: str,
        priority: int,
        numeric_evidence: tuple[str, ...],
        missing_core_predicates: tuple[str, ...],
        side_conditions: tuple[str, ...],
        would_trigger: tuple[str, ...],
        message: str,
    ) -> PendingFormulaHint | None:
        if not missing_core_predicates:
            return None
        return PendingFormulaHint(
            formula_name=formula_name,
            priority=priority,
            goal=self._goal_text(),
            numeric_evidence=numeric_evidence,
            missing_core_predicates=missing_core_predicates,
            side_conditions=side_conditions,
            would_trigger=would_trigger,
            message=message,
        )

    def _name_sort_key(self, name: str) -> tuple[str, str]:
        return (name.lower(), name)

    def _ordered_name_pair(self, a: str, b: str) -> tuple[str, str]:
        return tuple(sorted((a, b), key=self._name_sort_key))  # type: ignore[return-value]

    def _parse_predicate_text(self, text: str) -> tuple[str, tuple[str, ...]] | None:
        parts = tuple(part for part in text.split() if part)
        if not parts:
            return None
        return parts[0].lower(), parts[1:]

    def _normalized_coll_side_conditions(
        self, side_conditions: tuple[str, ...]
    ) -> tuple[tuple[str, tuple[str, str]], ...]:
        coll_rows: list[tuple[str, tuple[str, str]]] = []
        for cond in side_conditions:
            parsed = self._parse_predicate_text(cond)
            if parsed is None:
                continue
            predicate_name, names = parsed
            if predicate_name != "coll" or len(names) != 3:
                continue
            coll_rows.append((names[0], self._ordered_name_pair(names[1], names[2])))
        return tuple(sorted(coll_rows, key=lambda item: (self._name_sort_key(item[0]), item[1])))

    def _hint_semantic_key(self, hint: PendingFormulaHint) -> tuple[Any, ...]:
        if hint.formula_name == "MidlineLengthPending" and hint.missing_core_predicates:
            normalized_midps: list[tuple[str, tuple[str, str]]] = []
            for row in hint.missing_core_predicates:
                parsed_row = self._parse_predicate_text(row)
                if parsed_row is None:
                    normalized_midps = []
                    break
                predicate_name, names = parsed_row
                if predicate_name != "midp" or len(names) != 3:
                    normalized_midps = []
                    break
                normalized_midps.append((names[0], self._ordered_name_pair(names[1], names[2])))
            if normalized_midps:
                return (
                    hint.formula_name,
                    tuple(sorted(normalized_midps, key=lambda item: (self._name_sort_key(item[0]), item[1]))),
                )
        missing = hint.missing_core_predicates[0] if hint.missing_core_predicates else ""
        parsed = self._parse_predicate_text(missing)
        if parsed is not None:
            predicate_name, names = parsed
            if (
                hint.formula_name == "MidpointLengthPending"
                and predicate_name == "midp"
                and len(names) == 3
            ):
                return (
                    hint.formula_name,
                    names[0],
                    self._ordered_name_pair(names[1], names[2]),
                )
            if (
                hint.formula_name == "PythagoreanPending"
                and predicate_name == "perp"
                and len(names) == 4
                and names[1] == names[2]
            ):
                leg1 = self._ordered_name_pair(names[0], names[1])
                leg2 = self._ordered_name_pair(names[2], names[3])
                hypotenuse = self._ordered_name_pair(names[0], names[3])
                legs = tuple(sorted((leg1, leg2)))
                return (hint.formula_name, names[1], legs, hypotenuse)
            if (
                hint.formula_name == "AngleBisectorLengthPending"
                and predicate_name == "angle3_eq"
                and len(names) == 6
                and names[1] == names[4]
                and names[2] == names[3]
            ):
                return (
                    hint.formula_name,
                    names[1],
                    names[2],
                    self._ordered_name_pair(names[0], names[5]),
                )
            if (
                hint.formula_name == "ParallelInterceptPending"
                and predicate_name == "para"
                and len(names) == 4
            ):
                line1 = self._ordered_name_pair(names[0], names[1])
                line2 = self._ordered_name_pair(names[2], names[3])
                lines = tuple(sorted((line1, line2)))
                return (
                    hint.formula_name,
                    lines,
                    self._normalized_coll_side_conditions(hint.side_conditions),
                )
            if (
                hint.formula_name == "PerpendicularChordBisectorPending"
                and predicate_name == "perp"
                and len(names) == 4
            ):
                return (
                    hint.formula_name,
                    names[0],
                    names[1],
                    self._ordered_name_pair(names[2], names[3]),
                )
        return (
            hint.formula_name,
            hint.missing_core_predicates,
            hint.would_trigger,
            hint.message,
        )

    def _dedup_template_hints(self, hints: list[PendingFormulaHint]) -> list[PendingFormulaHint]:
        unique: list[PendingFormulaHint] = []
        seen: set[tuple[Any, ...]] = set()
        for hint in hints:
            key = self._hint_semantic_key(hint)
            if key in seen:
                continue
            seen.add(key)
            unique.append(hint)
        return unique

    def _cap(self, hints: list[PendingFormulaHint]) -> list[PendingFormulaHint]:
        return self._dedup_template_hints(hints)[: self.MAX_HINTS_PER_TEMPLATE]

    def _midpoint_length_hints(self) -> list[PendingFormulaHint]:
        target = self._goal_segment()
        if target is None:
            return []
        names = self.relevant_names
        hints: list[PendingFormulaHint] = []
        for m in names:
            for a, b in combinations([name for name in names if name != m], 2):
                related = {
                    self._seg_key(a, b),
                    self._seg_key(a, m),
                    self._seg_key(m, b),
                }
                if target not in related:
                    continue
                if not self.dep_graph.numerically_supports_midp(m, a, b):
                    continue
                missing = ()
                if not self._statement_in_graph("midp", m, a, b):
                    missing = (self._predicate_text("midp", m, a, b),)
                hint = self._make_hint(
                    formula_name="MidpointLengthPending",
                    priority=10,
                    numeric_evidence=(f"数值上 {m.upper()} 似乎是 {self._seg_text(a, b)} 的中点。",),
                    missing_core_predicates=missing,
                    side_conditions=(),
                    would_trigger=(
                        f"{self._seg_text(a, m)}={self._seg_text(m, b)}",
                        f"{self._seg_text(a, b)}={self._seg_text(a, m)}+{self._seg_text(m, b)}",
                    ),
                    message=(
                        f"数值上 {m.upper()} 似乎是 {self._seg_text(a, b)} 的中点。"
                        f"{self._proof_clause(missing)}可触发中点长度公式："
                        f"{self._seg_text(a, m)}={self._seg_text(m, b)}，"
                        f"{self._seg_text(a, b)}={self._seg_text(a, m)}+{self._seg_text(m, b)}。"
                    ),
                )
                if hint is not None:
                    hints.append(hint)
        return self._cap(hints)

    def _trig_func_text(self, predicate_name: str) -> str:
        return {
            "sinconst": "sin",
            "cosconst": "cos",
            "tanconst": "tan",
        }.get(predicate_name, predicate_name)

    def _trig_value_text(self, value: Any) -> str:
        return str(value)

    def _is_trivial_trig_value(self, predicate_name: str, value: Any) -> bool:
        text = self._trig_value_text(value).replace(" ", "")
        if predicate_name == "tanconst":
            return text in {"0", "0/1"}
        if predicate_name in {"sinconst", "cosconst"}:
            return text in {"0", "0/1", "1", "1/1", "-1", "-1/1"}
        return False

    def _graph_trig_statements(self) -> list[Statement]:
        relevant_set = set(self.relevant_names)
        out: list[Statement] = []
        for stmt in self.dep_graph.hyper_graph.keys():
            if stmt.predicate.NAME not in {"sinconst", "cosconst", "tanconst"}:
                continue
            if len(stmt.args) != 4:
                continue
            if not {stmt.args[0].name, stmt.args[1].name, stmt.args[2].name}.issubset(relevant_set):
                continue
            out.append(stmt)
        return out

    def _right_triangle_trig_pending_relation(
        self,
        predicate_name: str,
        x: str,
        y: str,
        z: str,
        *,
        right_vertex: str,
    ) -> tuple[str, tuple[frozenset[str], ...], str | None] | None:
        angle_text = self._angle_text(x, y, z)
        trig_text = self._trig_func_text(predicate_name)
        if right_vertex == z:
            if predicate_name == "sinconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(x, z)} / {self._seg_text(y, x)}",
                    (self._seg_key(x, z), self._seg_key(y, x)),
                    f"{self._seg_text(x, z)} = k·{self._seg_text(y, x)}",
                )
            if predicate_name == "cosconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(y, z)} / {self._seg_text(y, x)}",
                    (self._seg_key(y, z), self._seg_key(y, x)),
                    f"{self._seg_text(y, z)} = k·{self._seg_text(y, x)}",
                )
            if predicate_name == "tanconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(x, z)} / {self._seg_text(y, z)}",
                    (self._seg_key(x, z), self._seg_key(y, z)),
                    f"{self._seg_text(x, z)} = k·{self._seg_text(y, z)}",
                )
        if right_vertex == x:
            if predicate_name == "sinconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(x, z)} / {self._seg_text(y, z)}",
                    (self._seg_key(x, z), self._seg_key(y, z)),
                    f"{self._seg_text(x, z)} = k·{self._seg_text(y, z)}",
                )
            if predicate_name == "cosconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(y, x)} / {self._seg_text(y, z)}",
                    (self._seg_key(y, x), self._seg_key(y, z)),
                    f"{self._seg_text(y, x)} = k·{self._seg_text(y, z)}",
                )
            if predicate_name == "tanconst":
                return (
                    f"{trig_text}{angle_text} = {self._seg_text(x, z)} / {self._seg_text(y, x)}",
                    (self._seg_key(x, z), self._seg_key(y, x)),
                    f"{self._seg_text(x, z)} = k·{self._seg_text(y, x)}",
                )
        return None

    def _right_triangle_trig_angle_hints(self) -> list[PendingFormulaHint]:
        target_angle = self._angle_goal()
        if target_angle is None:
            return []
        names = self.relevant_names
        hints: list[PendingFormulaHint] = []
        for a, b, c in permutations(names, 3):
            if not self.dep_graph.numerically_supports_perp(a, b, b, c):
                continue
            for acute in ((b, a, c), (a, c, b)):
                missing_list: list[str] = []
                numeric_evidence: list[str] = [
                    f"数值上 {self._seg_text(a, b)} 似乎垂直 {self._seg_text(b, c)}。"
                ]
                if target_angle != acute:
                    if not self.dep_graph.numerically_supports_angle3_eq(
                        target_angle[0],
                        target_angle[1],
                        target_angle[2],
                        acute[0],
                        acute[1],
                        acute[2],
                    ):
                        continue
                    numeric_evidence.insert(
                        0,
                        f"数值上 {self._angle_text(*target_angle)} 似乎等于 {self._angle_text(*acute)}。",
                    )
                    if not self._statement_in_graph(
                        'angle3_eq',
                        target_angle[0],
                        target_angle[1],
                        target_angle[2],
                        acute[0],
                        acute[1],
                        acute[2],
                    ):
                        missing_list.append(
                            self._predicate_text(
                                'angle3_eq',
                                target_angle[0],
                                target_angle[1],
                                target_angle[2],
                                acute[0],
                                acute[1],
                                acute[2],
                            )
                        )
                if not self._statement_in_graph('perp', a, b, b, c):
                    missing_list.append(self._predicate_text('perp', a, b, b, c))
                missing = tuple(missing_list)
                if not missing:
                    continue
                formulas = (
                    f"sin{self._angle_text(b, a, c)}={self._seg_text(b, c)}/{self._seg_text(a, c)}",
                    f"cos{self._angle_text(b, a, c)}={self._seg_text(a, b)}/{self._seg_text(a, c)}",
                    f"tan{self._angle_text(b, a, c)}={self._seg_text(b, c)}/{self._seg_text(a, b)}",
                )
                if target_angle == acute:
                    message = (
                        f"数值上 {self._seg_text(a, b)} 似乎垂直 {self._seg_text(b, c)}。"
                        f"{self._proof_clause(missing)}可在直角三角形 {a.upper()}{b.upper()}{c.upper()} 中使用三角函数定义："
                        f"{formulas[0]}，{formulas[1]}，{formulas[2]}。"
                    )
                else:
                    message = (
                        f"数值上 {self._angle_text(*target_angle)} 似乎等于 {self._angle_text(*acute)}，"
                        f"且 {self._seg_text(a, b)} 似乎垂直 {self._seg_text(b, c)}。"
                        f"{self._proof_clause(missing)}可通过直角三角函数定义求 {self._angle_text(*target_angle)}。"
                    )
                hint = self._make_hint(
                    formula_name='RightTriangleTrigPending',
                    priority=70,
                    numeric_evidence=tuple(numeric_evidence),
                    missing_core_predicates=missing,
                    side_conditions=(self._predicate_text('ncoll', a, b, c),),
                    would_trigger=formulas,
                    message=message,
                )
                if hint is not None:
                    hints.append(hint)
        return hints

    def _right_triangle_trig_length_hints(self) -> list[PendingFormulaHint]:
        target = self._goal_segment()
        if target is None:
            return []
        hints: list[PendingFormulaHint] = []
        for stmt in self._graph_trig_statements():
            pred_name = stmt.predicate.NAME
            x, y, z, value = stmt.args
            if self._is_trivial_trig_value(pred_name, value):
                continue
            trig_value_text = self._trig_value_text(value)
            for right_vertex, perp_names in (
                (z.name, (x.name, z.name, z.name, y.name)),
                (x.name, (y.name, x.name, x.name, z.name)),
            ):
                relation = self._right_triangle_trig_pending_relation(
                    pred_name,
                    x.name,
                    y.name,
                    z.name,
                    right_vertex=right_vertex,
                )
                if relation is None:
                    continue
                equation, used_segments, scaled_template = relation
                if target not in used_segments:
                    continue
                p0, p1, q0, q1 = perp_names
                if not self.dep_graph.numerically_supports_perp(p0, p1, q0, q1):
                    continue
                missing = ()
                if not self._statement_in_graph('perp', p0, p1, q0, q1):
                    missing = (self._predicate_text('perp', p0, p1, q0, q1),)
                if not missing:
                    continue
                ratio_text = equation.split('=', 1)[1].strip()
                strengthened = (
                    f"{self._trig_func_text(pred_name)}{self._angle_text(x.name, y.name, z.name)}"
                    f" = {ratio_text} = {trig_value_text}"
                )
                derived = scaled_template.replace('k', trig_value_text) if scaled_template else None
                triangle_text = f"{x.name.upper()}{y.name.upper()}{z.name.upper()}"
                message = (
                    f"数值上 {self._seg_text(p0, p1)} 似乎垂直 {self._seg_text(q0, q1)}。"
                    f"{self._proof_clause(missing)}可在直角三角形 {triangle_text} 中使用"
                    f"{self._trig_func_text(pred_name)}定义：{strengthened}"
                )
                if derived is not None:
                    message += f"，从而 {derived}。"
                else:
                    message += "。"
                hint = self._make_hint(
                    formula_name='RightTriangleTrigPending',
                    priority=70,
                    numeric_evidence=(
                        f"数值上 {self._seg_text(p0, p1)} 似乎垂直 {self._seg_text(q0, q1)}。",
                        f"已知 {self._trig_func_text(pred_name)}{self._angle_text(x.name, y.name, z.name)} = {trig_value_text}。",
                    ),
                    missing_core_predicates=missing,
                    side_conditions=(self._predicate_text('ncoll', x.name, y.name, z.name),),
                    would_trigger=tuple(
                        item for item in (equation, strengthened, derived) if item is not None
                    ),
                    message=message,
                )
                if hint is not None:
                    hints.append(hint)
        return hints

    def _right_triangle_trig_hints(self) -> list[PendingFormulaHint]:
        hints: list[PendingFormulaHint] = []
        if self._angle_goal() is not None:
            hints.extend(self._right_triangle_trig_angle_hints())
        if self._goal_segment() is not None:
            hints.extend(self._right_triangle_trig_length_hints())
        return self._cap(hints)

    def _angle_bisector_hints(self) -> list[PendingFormulaHint]:
        target = self._goal_segment()
        if target is None:
            return []
        names = self.relevant_names
        hints: list[PendingFormulaHint] = []
        seen: set[tuple[str, str, str, str]] = set()
        for b in names:
            for x in names:
                if x == b:
                    continue
                for a in names:
                    if a in {b, x}:
                        continue
                    for c in names:
                        if c in {a, b, x}:
                            continue
                        key = (a, b, x, c)
                        if key in seen:
                            continue
                        seen.add(key)
                        related = {
                            self._seg_key(a, x),
                            self._seg_key(x, c),
                            self._seg_key(a, b),
                            self._seg_key(b, c),
                        }
                        if target not in related:
                            continue
                        if not self.dep_graph.numerically_supports_angle3_eq(a, b, x, x, b, c):
                            continue
                        if not self.dep_graph.numeric_coll(a, x, c):
                            continue
                        missing = ()
                        if not self._statement_in_graph("angle3_eq", a, b, x, x, b, c):
                            missing = (self._predicate_text("angle3_eq", a, b, x, x, b, c),)
                        hint = self._make_hint(
                            formula_name="AngleBisectorLengthPending",
                            priority=20,
                            numeric_evidence=(f"数值上 {self._angle_text(a, b, x)} 似乎等于 {self._angle_text(x, b, c)}。",),
                            missing_core_predicates=missing,
                            side_conditions=(
                                self._predicate_text("coll", a, x, c),
                                self._predicate_text("ncoll", a, b, c),
                            ),
                            would_trigger=(f"{self._seg_text(a, x)}路{self._seg_text(b, c)}={self._seg_text(x, c)}路{self._seg_text(a, b)}",),
                            message=(
                                f"数值上 {self._angle_text(a, b, x)} 似乎等于 {self._angle_text(x, b, c)}。"
                                f"{self._proof_clause(missing)}可触发角平分线定理："
                                f"{self._seg_text(a, x)}路{self._seg_text(b, c)}={self._seg_text(x, c)}路{self._seg_text(a, b)}。"
                            ),
                        )
                        if hint is not None:
                            hints.append(hint)
        return self._cap(hints)

    def _midline_hints(self) -> list[PendingFormulaHint]:
        target = self._goal_segment()
        if target is None:
            return []
        names = self.relevant_names
        hints: list[PendingFormulaHint] = []
        for d, e, a, b, c in permutations(names, 5):
            related = {
                self._seg_key(d, e),
                self._seg_key(b, c),
                self._seg_key(a, d),
                self._seg_key(d, b),
                self._seg_key(a, e),
                self._seg_key(e, c),
            }
            if target not in related:
                continue
            if not self.dep_graph.numerically_supports_midp(d, a, b):
                continue
            if not self.dep_graph.numerically_supports_midp(e, a, c):
                continue
            missing_list: list[str] = []
            if not self._statement_in_graph("midp", d, a, b):
                missing_list.append(self._predicate_text("midp", d, a, b))
            if not self._statement_in_graph("midp", e, a, c):
                missing_list.append(self._predicate_text("midp", e, a, c))
            missing = tuple(missing_list)
            hint = self._make_hint(
                formula_name="MidlineLengthPending",
                priority=30,
                numeric_evidence=(
                    f"数值上 {d.upper()} 似乎是 {self._seg_text(a, b)} 的中点。",
                    f"数值上 {e.upper()} 似乎是 {self._seg_text(a, c)} 的中点。",
                ),
                missing_core_predicates=missing,
                side_conditions=(self._predicate_text("ncoll", a, b, c),),
                would_trigger=(f"2{self._seg_text(d, e)}={self._seg_text(b, c)}",),
                message=(
                    f"数值上 {d.upper()} 似乎是 {self._seg_text(a, b)} 的中点，"
                    f"{e.upper()} 似乎是 {self._seg_text(a, c)} 的中点。"
                    f"{self._proof_clause(missing)}可触发中位线公式：2{self._seg_text(d, e)}={self._seg_text(b, c)}。"
                ),
            )
            if hint is not None:
                hints.append(hint)
        return self._cap(hints)

    def _pythagorean_hints(self) -> list[PendingFormulaHint]:
        target = self._goal_segment()
        if target is None:
            return []
        names = self.relevant_names
        hints: list[PendingFormulaHint] = []
        for a, b, c in permutations(names, 3):
            related = {
                self._seg_key(a, b),
                self._seg_key(b, c),
                self._seg_key(a, c),
            }
            if target not in related:
                continue
            if not self.dep_graph.numerically_supports_perp(a, b, b, c):
                continue
            missing = ()
            if not self._statement_in_graph("perp", a, b, b, c):
                missing = (self._predicate_text("perp", a, b, b, c),)
            hint = self._make_hint(
                formula_name="PythagoreanPending",
                priority=40,
                numeric_evidence=(f"数值上 {self._seg_text(a, b)} 似乎垂直 {self._seg_text(b, c)}。",),
                missing_core_predicates=missing,
                side_conditions=(self._predicate_text("ncoll", a, b, c),),
                would_trigger=(f"{self._seg_text(a, c)}²={self._seg_text(a, b)}²+{self._seg_text(b, c)}²",),
                message=(
                    f"数值上 {self._seg_text(a, b)} 似乎垂直 {self._seg_text(b, c)}。"
                    f"{self._proof_clause(missing)}可触发勾股定理："
                    f"{self._seg_text(a, c)}²={self._seg_text(a, b)}²+{self._seg_text(b, c)}²。"
                ),
            )
            if hint is not None:
                hints.append(hint)
        return self._cap(hints)

    def _parallel_intercept_hints(self) -> list[PendingFormulaHint]:
        target = self._goal_segment()
        if target is None:
            return []
        names = self.relevant_names
        hints: list[PendingFormulaHint] = []
        for a, d, b, e, c in permutations(names, 5):
            related = {
                self._seg_key(a, d),
                self._seg_key(a, b),
                self._seg_key(a, e),
                self._seg_key(a, c),
                self._seg_key(d, e),
                self._seg_key(b, c),
            }
            if target not in related:
                continue
            if not self.dep_graph.numerically_supports_para(d, e, b, c):
                continue
            if not self.dep_graph.numeric_coll(a, d, b):
                continue
            if not self.dep_graph.numeric_coll(a, e, c):
                continue
            missing = ()
            if not self._statement_in_graph("para", d, e, b, c):
                missing = (self._predicate_text("para", d, e, b, c),)
            hint = self._make_hint(
                formula_name="ParallelInterceptPending",
                priority=50,
                numeric_evidence=(
                    f"在 {d.upper()} 位于 {self._seg_text(a, b)}、{e.upper()} 位于 {self._seg_text(a, c)} 的结构下，"
                    f"数值上 {self._seg_text(d, e)} 似乎平行 {self._seg_text(b, c)}。",
                ),
                missing_core_predicates=missing,
                side_conditions=(
                    self._predicate_text("coll", a, d, b),
                    self._predicate_text("coll", a, e, c),
                    self._predicate_text("ncoll", a, b, c),
                ),
                would_trigger=(
                    f"{self._seg_text(a, d)}/{self._seg_text(a, b)}={self._seg_text(a, e)}/{self._seg_text(a, c)}={self._seg_text(d, e)}/{self._seg_text(b, c)}",
                ),
                message=(
                    f"在 {d.upper()} 位于 {self._seg_text(a, b)}、{e.upper()} 位于 {self._seg_text(a, c)} 的结构下，"
                    f"数值上 {self._seg_text(d, e)} 似乎平行 {self._seg_text(b, c)}。"
                    f"{self._proof_clause(missing)}可触发平行线截比："
                    f"{self._seg_text(a, d)}/{self._seg_text(a, b)}={self._seg_text(a, e)}/{self._seg_text(a, c)}={self._seg_text(d, e)}/{self._seg_text(b, c)}。"
                ),
            )
            if hint is not None:
                hints.append(hint)
        return self._cap(hints)

    def _perpendicular_chord_hints(self) -> list[PendingFormulaHint]:
        target = self._goal_segment()
        if target is None:
            return []
        names = self.relevant_names
        hints: list[PendingFormulaHint] = []
        for o, m, a, b in permutations(names, 4):
            related = {
                self._seg_key(a, m),
                self._seg_key(m, b),
                self._seg_key(a, b),
            }
            if target not in related:
                continue
            if not self.dep_graph.numerically_supports_perp(o, m, a, b):
                continue
            if not self.dep_graph.numeric_coll(a, m, b):
                continue
            if not self._circle_exists(o, a, b):
                continue
            missing = ()
            if not self._statement_in_graph("perp", o, m, a, b):
                missing = (self._predicate_text("perp", o, m, a, b),)
            hint = self._make_hint(
                formula_name="PerpendicularChordBisectorPending",
                priority=60,
                numeric_evidence=(f"数值上 {self._seg_text(o, m)} 似乎垂直 {self._seg_text(a, b)}。",),
                missing_core_predicates=missing,
                side_conditions=(
                    self._predicate_text("coll", a, m, b),
                    self._predicate_text("circle", o, a, b),
                ),
                would_trigger=(
                    f"{self._seg_text(a, m)}={self._seg_text(m, b)}",
                    f"{self._seg_text(a, b)}={self._seg_text(a, m)}+{self._seg_text(m, b)}",
                ),
                message=(
                    f"数值上 {self._seg_text(o, m)} 似乎垂直 {self._seg_text(a, b)}。"
                    f"{self._proof_clause(missing)}可由垂径定理触发 "
                    f"{self._seg_text(a, m)}={self._seg_text(m, b)}，"
                    f"{self._seg_text(a, b)}={self._seg_text(a, m)}+{self._seg_text(m, b)}。"
                ),
            )
            if hint is not None:
                hints.append(hint)
        return self._cap(hints)

    def _area_height_hints(self) -> list[PendingFormulaHint]:
        target = self._goal_segment()
        if target is None:
            return []
        hints: list[PendingFormulaHint] = []
        hints.extend(self._triangle_area_height_hints(target))
        hints.extend(self._parallelogram_area_height_hints(target))
        hints.extend(self._trapezoid_area_height_hints(target))
        return self._cap(hints)

    def _triangle_area_height_hints(self, target: frozenset[str]) -> list[PendingFormulaHint]:
        hints: list[PendingFormulaHint] = []
        for st in self._find_sconsts("triangle"):
            a, b, c = (p.name for p in st.args[1:-1])
            for base0, base1, vertex in ((a, b, c), (b, c, a), (c, a, b)):
                if target != self._seg_key(base0, base1):
                    continue
                if not (
                    self._has_lconst_like(base0, base1)
                    or target == self._seg_key(base0, base1)
                ):
                    continue
                if self._visible_height_exists(base0, base1, vertex):
                    continue
                missing = (self._predicate_text("perp", vertex, "H", base0, base1),)
                hint = self._make_hint(
                    formula_name="TriangleBaseHeightAreaPending",
                    priority=80,
                    numeric_evidence=(
                        f"当前目标边为 {self._seg_text(base0, base1)}，但图中没有可见的这条边上的高。",
                    ),
                    missing_core_predicates=missing,
                    side_conditions=(f"H lies on {self._seg_text(base0, base1)}",),
                    would_trigger=(
                        f"S_{a.upper()}{b.upper()}{c.upper()} = 1/2·{self._seg_text(base0, base1)}·{vertex.upper()}H",
                    ),
                    message=(
                        f"当前目标边为 {self._seg_text(base0, base1)}，但缺少 {self._seg_text(base0, base1)} 边上的高。"
                        f"若能构造点 H 并证明 {vertex.upper()}H ⊥ {self._seg_text(base0, base1)}，"
                        f"则可触发三角形底高面积公式："
                        f"S_{a.upper()}{b.upper()}{c.upper()} = 1/2·{self._seg_text(base0, base1)}·{vertex.upper()}H。"
                    ),
                )
                if hint is not None:
                    hints.append(hint)
        return hints

    def _parallelogram_area_height_hints(self, target: frozenset[str]) -> list[PendingFormulaHint]:
        hints: list[PendingFormulaHint] = []
        for st in self._find_sconsts("parallelogram"):
            a, b, c, d = (p.name for p in st.args[1:-1])
            variants = ((a, b, c), (a, b, d), (b, c, a), (b, c, d))
            for base0, base1, vertex in variants:
                if target != self._seg_key(base0, base1):
                    continue
                if not (
                    self._has_lconst_like(base0, base1)
                    or target == self._seg_key(base0, base1)
                ):
                    continue
                if self._visible_height_exists(base0, base1, vertex):
                    continue
                missing = (self._predicate_text("perp", vertex, "H", base0, base1),)
                hint = self._make_hint(
                    formula_name="ParallelogramAreaPending",
                    priority=81,
                    numeric_evidence=(
                        f"当前目标涉及底边 {self._seg_text(base0, base1)}，但图中没有可见的平行四边形高。",
                    ),
                    missing_core_predicates=missing,
                    side_conditions=(f"H lies on {self._seg_text(base0, base1)}",),
                    would_trigger=(f"S = {self._seg_text(base0, base1)}·{vertex.upper()}H",),
                    message=(
                        f"当前目标涉及底边 {self._seg_text(base0, base1)}，但缺少平行四边形在 {self._seg_text(base0, base1)} 边上的高。"
                        f"若能构造点 H 并证明 {vertex.upper()}H ⊥ {self._seg_text(base0, base1)}，"
                        f"则可触发平行四边形面积公式：S = {self._seg_text(base0, base1)}·{vertex.upper()}H。"
                    ),
                )
                if hint is not None:
                    hints.append(hint)
        return hints

    def _trapezoid_area_height_hints(self, target: frozenset[str]) -> list[PendingFormulaHint]:
        hints: list[PendingFormulaHint] = []
        for st in self._find_sconsts("trapezoid"):
            a, b, c, d = (p.name for p in st.args[1:-1])
            if target != self._seg_key(a, b) and target != self._seg_key(c, d):
                continue
            if not (self._has_lconst_like(a, b) or target == self._seg_key(a, b)):
                continue
            if not (self._has_lconst_like(c, d) or target == self._seg_key(c, d)):
                continue
            if self._visible_height_exists(a, b, c) or self._visible_height_exists(a, b, d):
                continue
            missing = (self._predicate_text("perp", "D", "H", a, b),)
            hint = self._make_hint(
                formula_name="TrapezoidAreaPending",
                priority=82,
                numeric_evidence=(
                    f"当前目标涉及梯形底边 {self._seg_text(a, b)} 和 {self._seg_text(c, d)}，但图中没有可见的对应高。",
                ),
                missing_core_predicates=missing,
                side_conditions=(f"H lies on {self._seg_text(a, b)}",),
                would_trigger=(f"S = ({self._seg_text(a, b)}+{self._seg_text(c, d)})·DH/2",),
                message=(
                    f"当前目标涉及梯形底边 {self._seg_text(a, b)} 和 {self._seg_text(c, d)}，但缺少对应的高。"
                    f"若能构造点 H 并证明 DH ⊥ {self._seg_text(a, b)}，"
                    f"则可触发梯形面积公式：S = ({self._seg_text(a, b)}+{self._seg_text(c, d)})·DH/2。"
                ),
            )
            if hint is not None:
                hints.append(hint)
        return hints


