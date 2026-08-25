from __future__ import annotations
from typing import Any

from newclid.algebraic_reasoning.angle3_system import ThreePointAngleSystem
from newclid.algebraic_reasoning.area3_system import Area3System
from newclid.algebraic_reasoning.affine_system import AffineEquationSystem
from newclid.algebraic_reasoning.residual_pool import ResidualEquationPool
from newclid.algebraic_reasoning.tables import Table

config: dict[Any, Any] = dict()


class AlgebraicManipulator:
    def __init__(self) -> None:
        self.verbose = config.get("verbose", "")
        self.atable = Table(verbose=("a" in self.verbose))
        self.rtable = Table(verbose=("r" in self.verbose))
        self.angle3_system = ThreePointAngleSystem()
        self.length_system = AffineEquationSystem("length_affine")
        self.ratio_system = AffineEquationSystem("ratio_log_affine")
        self.area3_system = Area3System()
        self.residual_pool = ResidualEquationPool()
