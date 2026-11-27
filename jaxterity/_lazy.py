# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""A package's public names loaded on first use (PEP 562, as SPEC 1 sets out).

A package whose submodules are heavy (the engine, MJX, the fitters) keeps every
public name where it was and imports the submodule that defines it only when the
name is first read. So loading a robot, reading a capture or planning a capture
imports what that work needs, and not the engine: a capture plan's process no
longer imports ``jaxonomy``. A package lists its names in ``TYPE_CHECKING``
imports, for type checkers, and in the map it hands :func:`attach`.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any


def attach(
    package: str, exports: Mapping[str, Iterable[str]]
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """The package's ``__getattr__`` and ``__dir__``.

    Parameters
    ----------
    package
        The package's ``__name__``.
    exports
        Each submodule (relative, ``".plan"``, or absolute) to the public names
        it defines.

    Returns
    -------
    tuple
        ``(__getattr__, __dir__)``. A name in ``exports`` is read from its
        submodule, imported then, and kept on the package; any other name that
        is a submodule is imported, as ``package.submodule`` was reachable when
        the package imported it eagerly.
    """
    where = {name: module for module, names in exports.items() for name in names}

    def __getattr__(name: str) -> Any:
        module = where.get(name)
        if module is not None:
            value = getattr(importlib.import_module(module, package), name)
            setattr(sys.modules[package], name, value)
            return value
        if not name.startswith("__"):
            try:
                return importlib.import_module(f"{package}.{name}")
            except ModuleNotFoundError as exc:
                if exc.name != f"{package}.{name}":
                    raise
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        return sorted(set(vars(sys.modules[package])) | set(where))

    return __getattr__, __dir__
