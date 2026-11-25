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
each test runs with automatic collection off, and between tests one
collection frees its cycles and freezes what survives (``gc.freeze``), so the
next collection walks only what the next test made. No test reads the
collector; an explicit ``gc.collect()`` in a test still runs.
``JAXTERITY_TEST_GC=default`` runs the suite with CPython's own collection.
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


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """After a test's teardown, free its cycles and freeze what survives."""
    yield
    if _HELD:
        gc.collect()
        gc.freeze()
