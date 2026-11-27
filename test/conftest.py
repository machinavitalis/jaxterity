# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors

"""Shared pytest fixtures for the Jaxterity test suite.

Tolerance fixtures, vmap-consistency helpers, and zoo-robot fixtures are added
as the suite grows.

The cyclic garbage collector is held while a test runs. Tracing and compiling
a JAX program allocates millions of objects that outlive CPython's young
generations, so the collector keeps running full collections inside a test,
and each full collection walks every object the process holds: the imported
libraries, the compiled caches and every earlier test's survivors. Instead,
each test runs with automatic collection off, and after it one collection
frees its cycles and freezes what survives (``gc.freeze``), so the next
collection walks only what the next test made. That collection runs once
pytest has let go of the test's fixture values, so none of them is frozen.
No test reads the collector; an explicit ``gc.collect()`` in a test still
runs. ``JAXTERITY_TEST_GC=default`` runs the suite with CPython's own
collection.

A module's compiled programs go with it. After a module's last test, and
its module-scoped fixtures' teardown, JAX's caches and Jaxterity's kept
programs (:mod:`jaxterity.compiled`) are cleared and what was frozen is
collected again, so a frozen object that died since is freed. A long run's
memory is then what one module holds, not what every module before it did.
A later module that runs a program again compiles it again, or reads it
from JAX's persistent compilation cache when one is set.
"""

import gc
import os

import pytest

_HELD = os.environ.get("JAXTERITY_TEST_GC", "held") != "default"


def pytest_collection_finish(session):
    """Freeze what importing and collecting the suite left alive."""
    if _HELD:
        gc.collect()
        gc.freeze()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """Run the test itself with automatic collection off."""
    if not _HELD:
        yield
        return
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def _release_compiled_programs():
    """Drop every compiled program JAX and Jaxterity keep, and what held them."""
    import jax

    from jaxterity import compiled

    jax.clear_caches()
    compiled.cache_clear()
    if _HELD:
        gc.unfreeze()
    gc.collect()


@pytest.fixture
def release_programs_after_each_test():
    """For a module whose tests share no compiled program: each test's programs are
    released after it, not kept to the module's end, so the module's peak memory is
    its heaviest test's. A module opts in with
    ``pytestmark = pytest.mark.usefixtures("release_programs_after_each_test")``."""
    yield
    import jax

    jax.clear_caches()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """After a test and pytest's hold on its fixture values, free its cycles and
    freeze what survives; after a module's last test, release the module."""
    yield
    if nextitem is None or nextitem.path != item.path:
        _release_compiled_programs()
    elif _HELD:
        gc.collect()
    if _HELD:
        gc.freeze()
