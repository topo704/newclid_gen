from types import SimpleNamespace
import unittest
from unittest.mock import patch

import sympy as sp

from newclid.algebraic_reasoning.equation_record import EquationRecord
from newclid.data_generation.compute_closure import build_angle_formula_pool
from newclid.data_generation.reasoning_graph import _nonlocal_supplementary_edges


def _supp_record(left: str, right: str, *, dependencies=()):
    equation = sp.Eq(sp.Symbol(left) + sp.Symbol(right), 1, evaluate=False)
    return EquationRecord(
        eq=equation,
        kind="angle3_affine",
        source_rule="angle3_supp",
        source_predicates=("angle3_supp",),
        dependencies=tuple(dependencies),
        free_symbols=tuple(sorted(equation.free_symbols, key=lambda item: item.name)),
        canonical_key=f"angle3_supp::{left}::{right}",
    )


class Angle3SupplementarySemanticsTest(unittest.TestCase):
    def test_nonlocal_supplementary_record_is_not_a_teaching_formula(self):
        # ∠BOC + ∠CAO can happen to equal pi in a particular configuration,
        # but it is not a local linear pair because its vertices differ.
        record = _supp_record("ANG3__b__o__c", "ANG3__c__a__o")
        self.assertFalse(build_angle_formula_pool((record,)).instances)

    def test_local_linear_pair_remains_a_teaching_formula(self):
        # ∠BOC + ∠COA has common vertex O, common ray OC and opposite rays OB/OA.
        record = _supp_record(
            "ANG3__b__o__c",
            "ANG3__c__o__a",
            dependencies=(SimpleNamespace(dep_graph=object()),),
        )
        opposite = SimpleNamespace(check=lambda: True)
        with patch("newclid.statement.Statement.from_tokens", return_value=opposite):
            pool = build_angle_formula_pool((record,))
        self.assertEqual(len(pool.instances), 1)
        formula = next(iter(pool.instances.values()))
        self.assertEqual(formula.metadata["angle_relation_kind"], "local_linear_pair")

    def test_export_guard_rejects_legacy_cross_vertex_supplementary_edge(self):
        graph = {
            "hyperedges": [
                {
                    "output": "event:bad",
                    "core_formula": {
                        "formula_name": "angle3_supp",
                        "symbols": ["ANG3__b__o__c", "ANG3__c__a__o"],
                    },
                }
            ]
        }
        self.assertEqual(
            _nonlocal_supplementary_edges(graph),
            [{"goal": "event:bad", "reason": "different_vertices"}],
        )
