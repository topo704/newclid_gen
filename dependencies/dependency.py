from __future__ import annotations
import logging
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from newclid.statement import Statement

NUMERICAL_CHECK = "Numerical Check"
DIAGRAM_TOPOLOGY = "DiagramTopology[trusted_problem_coordinates]"
IN_PREMISES = "Premise"
TRIVIAL = "Trivial"
NUMERIC_COMPUTE = "NumericCompute"


class Dependency(NamedTuple):
    """Dependency is a directed hyper-edge of the StatementsHyperGraph.

    It links a statement to a list of statements that justify it
    and their own dependencies.

    .. image:: ../_static/images/dependency_building/dependency_structure.svg

    """

    statement: Statement
    reason: str
    why: tuple[Statement, ...]

    def add(self, *, skip_numerical_check: bool = False):
        if self.reason == IN_PREMISES:
            logging.debug(f"Adding premise: {self.statement.pretty()}")
        dep_graph = self.statement.dep_graph
        relaxed_numeric = bool(
            getattr(dep_graph, "relax_matcher_numerical_checks", False)
            and (
                self.statement in getattr(dep_graph, "relaxed_numerical_statements", set())
                or any(
                    premise in getattr(dep_graph, "relaxed_numerical_statements", set())
                    for premise in self.why
                )
            )
        )
        if (
            not skip_numerical_check
            and not relaxed_numeric
            and not self.statement.check_numerical()
        ):
            raise Exception(
                f"Adding a dependency {self.pretty()} the conclusion of which is numerically false"
            )
        existing = dep_graph.hyper_graph.get(self.statement)
        if existing is not None:
            if self._should_upgrade_existing_dependency(existing):
                dep_graph.hyper_graph[self.statement] = self
                dep_graph.relaxed_numerical_statements.discard(self.statement)
                dep_graph.note_statement_added(self.statement)
            return
        if relaxed_numeric:
            dep_graph.check_numerical[self.statement] = True
            dep_graph.relaxed_numerical_statements.add(self.statement)
        dep_graph.hyper_graph[self.statement] = self
        dep_graph.note_statement_added(self.statement)
        self.statement.predicate.add(self)

    def _should_upgrade_existing_dependency(self, existing: "Dependency") -> bool:
        """Let atomic premises replace weaker numerically-derived dependencies."""

        incoming_atomic_premise = self.reason == IN_PREMISES and not self.why
        existing_atomic_premise = existing.reason == IN_PREMISES and not existing.why
        return incoming_atomic_premise and not existing_atomic_premise

    def with_new(self, statement: Statement) -> Dependency:
        return Dependency(statement, self.reason, self.why)

    @classmethod
    def mk(
        cls, statement: Statement, reason: str, why: tuple[Statement, ...]
    ) -> Dependency:
        why = tuple(sorted(set(why), key=lambda x: repr(x)))
        return Dependency(statement, reason, why)

    def pretty(self):
        return f"{self.statement.pretty()} <={self.reason} {', '.join(s.pretty() for s in self.why)}"
