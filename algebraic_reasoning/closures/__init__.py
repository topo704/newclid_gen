"""Lazy exports for angle/length closures.

``numeric_solver`` imports ``angle_closure`` while ``length_closure`` needs a
helper defined later in ``numeric_solver``.  Eagerly importing both modules
from this package initializer therefore creates a circular import during
normal solver startup.  Keep the historical package-level API, but load each
closure module only when one of its exports is requested.
"""

from importlib import import_module


_ANGLE_EXPORTS = {
    "AngleClosureContext",
    "AngleClosureResult",
    "AngleEquationExtractor",
    "AngleTarget",
    "build_angle_target",
    "run_angle_closure",
}
_LENGTH_EXPORTS = {
    "ExtractedLengthBundle",
    "LengthClosureContext",
    "LengthClosureResult",
    "LengthEquationExtractor",
    "LengthTarget",
    "build_length_target",
    "run_length_closure",
}
__all__ = sorted(_ANGLE_EXPORTS | _LENGTH_EXPORTS)


def __getattr__(name: str):
    if name in _ANGLE_EXPORTS:
        module = import_module("newclid.algebraic_reasoning.closures.angle_closure")
    elif name in _LENGTH_EXPORTS:
        module = import_module("newclid.algebraic_reasoning.closures.length_closure")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value
