"""DDAR geometric symbolic solver package"""

try:
    from newclid.agent.agents_interface import DeductiveAgent
    from newclid.agent.ddarn import DDARN
    from newclid.agent.human_agent import HumanAgent
except Exception:  # pragma: no cover
    DeductiveAgent = object  # type: ignore[assignment]
    DDARN = None  # type: ignore[assignment]
    HumanAgent = None  # type: ignore[assignment]

AGENTS_REGISTRY: dict[str, type[DeductiveAgent] | None] = {
    "ddarn": DDARN,
    "human_agent": HumanAgent,
}

__all__ = [
    "AGENTS_REGISTRY",
    "DDARN",
    "DeductiveAgent",
    "GeometricSolver",
    "GeometricSolverBuilder",
    "HumanAgent",
]


def __getattr__(name: str):
    if name == "matchinC":
        import importlib

        return importlib.import_module("newclid.matchinC")
    if name in {"GeometricSolver", "GeometricSolverBuilder"}:
        from newclid.api import GeometricSolver, GeometricSolverBuilder

        return {
            "GeometricSolver": GeometricSolver,
            "GeometricSolverBuilder": GeometricSolverBuilder,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
