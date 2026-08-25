"""Implements objects to represent problems, theorems, proofs, traceback."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from newclid.formulations.clause import Clause, translate_sentence
from newclid.tools import atomize, reshape

if TYPE_CHECKING:
    pass


class ProblemJGEX(NamedTuple):
    """Describe one problem to solve."""

    name: str
    constructions: tuple[Clause, ...]
    assumptions: tuple[tuple[str, ...], ...]
    goals: tuple[tuple[str, ...], ...]

    def __str__(self) -> str:
        left_parts: list[str] = [str(c) for c in self.constructions if str(c).strip()]
        left_parts.extend("assume " + " ".join(a) for a in self.assumptions)
        left = "; ".join(left_parts)
        right = "; ".join(" ".join(goal) for goal in self.goals)
        if right:
            return f"{left} ? {right}"
        return left

    @classmethod
    def parse_txt_file(cls, fname: Path) -> dict[str, ProblemJGEX]:
        with open(fname, "r") as f:
            lines = f.read().split("\n")

        lines = [line for line in lines if line]
        data = [
            cls.from_text(url + "\n" + problem) for (url, problem) in reshape(lines, 2)
        ]
        return {p.name: p for p in data}

    @classmethod
    def from_text(cls, s: str) -> ProblemJGEX:
        """Load a problem from a str object."""
        name = ""
        if "\n" in s:
            name, s = s.split("\n")

        if "?" in s:
            constructions_str, goals_str = atomize(s, "?")
        else:
            constructions_str, goals_str = s, ""

        assumptions: list[tuple[str, ...]] = []
        construction_levels: list[str] = []
        for level in atomize(constructions_str, ";"):
            if not level:
                continue
            trimmed = level.strip()
            parts = trimmed.split(None, 1)
            if parts and parts[0].lower() == "assume":
                content = parts[1].strip() if len(parts) > 1 else ""
                if content:
                    assumptions.append(atomize(content))
            else:
                construction_levels.append(trimmed)

        construction_joined = "; ".join(construction_levels)
        problem = ProblemJGEX(
            name=name,
            constructions=Clause.parse_line(construction_joined)
            if construction_joined
            else (),
            assumptions=tuple(assumptions),
            goals=tuple(atomize(g) for g in atomize(goals_str, ";"))
            if len(goals_str) > 0
            else (),
        )
        return problem

    @classmethod
    def from_file(cls, problems_path: Path, problem_name: str) -> ProblemJGEX:
        """
        `tranlate = True` by default for better LLM training
        """
        problems = ProblemJGEX.parse_txt_file(problems_path)
        if problem_name not in problems:
            print(problem_name, "!!", problems.keys())
            raise ValueError(f"{problem_name} not found in {list(problems.keys())}")
        return problems[problem_name]

    def with_more_construction(self, constructions: str) -> ProblemJGEX:
        return ProblemJGEX(
            name=self.name,
            constructions=self.constructions + Clause.parse_line(constructions),
            assumptions=self.assumptions,
            goals=self.goals,
        )

    def renamed(self) -> ProblemJGEX:
        mp: dict[str, str] = {}
        for construction in self.constructions:
            for point in construction.points:
                point = point.split("@")[0]
                if point not in mp:
                    mp[point] = chr(ord("a") + len(mp))
        return ProblemJGEX(
            self.name,
            tuple(construction.renamed(mp) for construction in self.constructions),
            tuple(translate_sentence(mp, s) for s in self.assumptions),
            tuple(translate_sentence(mp, s) for s in self.goals),
        )

    def points(self) -> tuple[str, ...]:
        s: set[str] = set()
        for construction in self.constructions:
            for p in construction.points:
                s.add(p)
        return tuple(s)
