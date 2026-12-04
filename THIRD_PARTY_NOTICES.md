# Third-Party Notices

Jaxterity is licensed under the [MIT License](LICENSE.md). It **depends on** the
packages below (declared in `pyproject.toml`) but does not bundle or redistribute
their source — each remains under its own license.

All runtime dependencies are under permissive, MIT-compatible licenses
(MIT / Apache-2.0 / BSD). **No copyleft (GPL/LGPL/AGPL) dependency is present.**

> License identifiers reflect each project's stated license to the best of our
> knowledge; the authoritative license is the upstream project's. Verify there
> if it matters for your use.

| Package | License (typical SPDX) |
|---|---|
| jaxonomy | MIT (sibling project this builds on) |
| jax | Apache-2.0 |
| mujoco (MJX) | Apache-2.0 |
| optimistix | Apache-2.0 |
| numpy | BSD-3-Clause |
| pydantic | MIT |
| blake3 (python binding) | Apache-2.0 / MIT |

## Bundled model data

The reference-robot zoo bundles upstream robot models, most of them reduced.
Each keeps its upstream license; the full table, with upstream paths and the
tutorial render assets under `examples/assets/`, is in `AGENTS/LIBRARIES.md`.

| Bundled in | Upstream | License |
|---|---|---|
| `jaxterity/zoo/cartpole` | bulletphysics/bullet3 | zlib |
| `jaxterity/zoo/so100` | TheRobotStudio/SO-ARM100 | Apache-2.0 |
| `jaxterity/zoo/unitree_g1` | google-deepmind/mujoco_menagerie (Unitree Robotics) | BSD-3-Clause |
| `jaxterity/zoo/crazyflie` | google-deepmind/mujoco_menagerie (whoenig) | MIT |
| `jaxterity/zoo/x500` | PX4/PX4-gazebo-models | BSD-3-Clause, © 2022 PX4 Autopilot for Drones |
| `jaxterity/zoo/crazyflie` (rotor values only) | utiasDSL/gym-pybullet-drones | MIT, © 2020 Jacopo Panerati |

## Provenance

Jaxterity is original work that builds on **Jaxonomy** (MIT). Apart from the
bundled model and render data, it is not derived from any other codebase.
