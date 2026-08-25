"""Start the base runner with audited Windows extension compatibility.

The base checkout is kept read-only.  When it has no Python 3.11 extension,
the launcher may load the GenesisGeo binary only after verifying that the
corresponding C++ source is byte-for-byte identical in both trees.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import runpy
import sys
from pathlib import Path
from typing import Any


EXTENSIONS = (
    ("newclid.matchinC", Path("matchinC")),
    ("newclid.dependencies.geometry", Path("dependencies") / "geometry"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_extension(root: Path, relative_stem: Path) -> Path | None:
    parent = root / relative_stem.parent
    stem = relative_stem.name
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        candidate = parent / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate.resolve()
    return None


def _load_base_package(base_root: Path) -> None:
    init_path = base_root / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "newclid",
        init_path,
        submodule_search_locations=[str(base_root)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create base package spec from {init_path}")
    package = importlib.util.module_from_spec(spec)
    sys.modules["newclid"] = package
    spec.loader.exec_module(package)


def _load_extension(module_name: str, extension_path: Path) -> None:
    parent_name = module_name.rpartition(".")[0]
    if parent_name and parent_name != "newclid":
        importlib.import_module(parent_name)
    spec = importlib.util.spec_from_file_location(module_name, extension_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create extension spec for {module_name}: {extension_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)


def _prepare_extensions(base_root: Path, compat_root: Path) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for module_name, relative_stem in EXTENSIONS:
        extension_path = _find_extension(base_root, relative_stem)
        source_kind = "base"
        base_source = base_root / relative_stem.with_suffix(".cpp")
        compat_source = compat_root / relative_stem.with_suffix(".cpp")
        base_source_hash = _sha256(base_source) if base_source.is_file() else None
        compat_source_hash = None
        if extension_path is None:
            extension_path = _find_extension(compat_root, relative_stem)
            source_kind = "compat_identical_source"
            if extension_path is None:
                raise FileNotFoundError(
                    f"no compatible extension found for {module_name} under {base_root} or {compat_root}"
                )
            if not base_source.is_file() or not compat_source.is_file():
                raise FileNotFoundError(
                    f"cannot audit C++ sources for compatibility module {module_name}"
                )
            compat_source_hash = _sha256(compat_source)
            if base_source_hash != compat_source_hash:
                raise RuntimeError(
                    f"refusing incompatible extension {module_name}: source hashes differ"
                )
        _load_extension(module_name, extension_path)
        audits.append(
            {
                "module": module_name,
                "extension_path": str(extension_path),
                "extension_sha256": _sha256(extension_path),
                "source_kind": source_kind,
                "base_source": str(base_source),
                "base_source_sha256": base_source_hash,
                "compat_source": str(compat_source) if source_kind != "base" else None,
                "compat_source_sha256": compat_source_hash,
            }
        )
    return audits


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--base-root", required=True, type=Path)
    parser.add_argument("--compat-root", required=True, type=Path)
    parser.add_argument("--base-runner", required=True, type=Path)
    parser.add_argument("--audit-out", required=True, type=Path)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    base_root = args.base_root.resolve()
    compat_root = args.compat_root.resolve()
    base_runner = args.base_runner.resolve()
    _load_base_package(base_root)
    extensions = _prepare_extensions(base_root, compat_root)
    package_path = Path(sys.modules["newclid"].__file__).resolve()
    expected_package_path = (base_root / "__init__.py").resolve()
    if package_path != expected_package_path:
        raise RuntimeError(
            f"base package isolation failed: imported {package_path}, expected {expected_package_path}"
        )
    audit = {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "base_root": str(base_root),
        "base_package": str(package_path),
        "base_runner": str(base_runner),
        "compat_root": str(compat_root),
        "extensions": extensions,
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    runner_args = list(args.runner_args)
    if runner_args and runner_args[0] == "--":
        runner_args.pop(0)
    sys.argv = [str(base_runner), *runner_args]
    runpy.run_path(str(base_runner), run_name="__main__")


if __name__ == "__main__":
    main()
