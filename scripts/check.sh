#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxterity Authors
#
# Local check. Mirrors the GitHub Actions workflow (.github/workflows/ci.yml)
# `lint` and `test` jobs: ruff lint, ruff format, mypy, pytest. CI shards the
# suite across runners; this runs it in one pass. Keep the two in sync.
#
# Usage (from anywhere):  bash scripts/check.sh
# Exit code is non-zero if any check fails (so it can block a merge).
set -euo pipefail

# Run from the jaxterity project root regardless of caller's CWD.
cd "$(dirname "$0")/.."

# JAX's persistent compilation cache, as CI's test job sets it: in the environment
# JAX starts with, never through jax.config. A program the suite compiles again
# (the same lowered module under the same options, on this backend and these
# versions) is read back instead of compiled. Unlike CI's, it is fresh for every
# run and removed after, so a run's time never includes an earlier run's cache.
# JAXTERITY_TEST_JIT_CACHE=off runs without it.
if [ "${JAXTERITY_TEST_JIT_CACHE:-on}" != "off" ]; then
  JAX_COMPILATION_CACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/jaxterity-check-jit.XXXXXX")"
  export JAX_COMPILATION_CACHE_DIR
  trap 'rm -rf "$JAX_COMPILATION_CACHE_DIR"' EXIT
fi

run() {
  echo ""
  echo "== $1 =="
  shift
  "$@"
}

run "ruff check"          python -m ruff check .
run "ruff format --check" python -m ruff format --check .
run "mypy jaxterity/"     python -m mypy jaxterity/
# Mirror ci.yml's PR `test` job: exclude the nightly long-form sweep (run it
# with `pytest -m nightly`, as the ci.yml `nightly` job does). `hardware` tests
# need a physical servo bus and `pi` tests assert real-wall-clock timing on a
# specific host; both are excluded here (run them on the bench / target).
run "pytest"              python -m pytest test -m "not nightly and not hardware and not pi and not render and not external_data" -q

echo ""
echo "All checks passed (PR tier; run 'pytest -m nightly' for the long-form sweep)."
