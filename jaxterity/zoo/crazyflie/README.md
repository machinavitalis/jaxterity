# Crazyflie 2.0 (zoo reference robot)

A 27 g nano-quadrotor from Bitcraze — the zoo's first flyer.

```python
from jaxterity import zoo
import jax.numpy as jnp

drone = zoo.load("crazyflie")          # floating-base free body (nq=7, nv=6)

f = zoo.crazyflie.thrust_dynamics()    # f(state, u) -> dstate, jit/vmap-able
state = jnp.array([0, 0, 0.1, 1, 0, 0, 0,   0, 0, 0, 0, 0, 0.0])  # level, at rest
u = zoo.crazyflie.hover_control()      # [m·g, 0, 0, 0] — thrust at weight
dstate = f(state, u)                   # vertical accel ≈ 0 (hover equilibrium)
```

- **Body:** a single rigid body (mass 0.027 kg) on a 6-DoF `FLOATING` base.
  A quadrotor has no meaningful fixed-base form (a welded body has zero DOF), so
  `load()` is floating-base only. `state = [x y z, quat(w,x,y,z), v(3), ω(3)]`.
- **Control:** a body **wrench** `u = [thrust (N), Mx, My, Mz (N·m)]` — total
  thrust along body +z plus three body moments, exactly the lumped model the
  upstream MJCF uses (a `body_thrust` + `x/y/z_moment` actuator at a site).
  `control_to_generalized_force` maps it to the free base's generalized force:
  the thrust is rotated into the world frame by the current attitude, the
  moments are already body-frame (the free joint's rotational coordinate).
- **Rotor speeds:** the same body driven by its four shaft speeds in rad/s,
  `rotor_dynamics()` giving `f(state, rotor_speeds, wind)` and
  `hover_rotor_speeds()` (about 1516 rad/s each). Rotors are indexed in PX4's
  "Quadrotor x" order, which is Bitcraze's motors M1, M3, M4, M2:

  | index | place | motor | spin from above | hub x, y (m) |
  |---|---|---|---|---|
  | 0 | front right | M1 | counter-clockwise | 0.028, −0.028 |
  | 1 | rear left | M3 | counter-clockwise | −0.028, 0.028 |
  | 2 | front left | M4 | clockwise | 0.028, 0.028 |
  | 3 | rear right | M2 | clockwise | −0.028, −0.028 |

  `k_f` 2.88e-8 N·s²/rad², `k_m` 7.24e-10 N·m·s²/rad², top speed 2273 rad/s,
  horizontal drag 9.1785e-7 N per (rad/s) per (m/s), from `cf2x.urdf` and
  `BaseAviary` of
  [`utiasDSL/gym-pybullet-drones`](https://github.com/utiasDSL/gym-pybullet-drones/tree/781e4340fd1a83d643ae8f874b9ec0172d0a99d3/gym_pybullet_drones)
  (MIT, © 2020 Jacopo Panerati), whose file credits Förster's 2015 ETH Zurich
  identification of the vehicle. The mass and inertia stay the menagerie
  model's, whose inertia differs from that file's.
- **Source:** [`google-deepmind/mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie)
  — `bitcraze_crazyflie_2/cf2.xml`.
- **License:** MIT (© 2024 whoenig). The upstream `LICENSE` is vendored
  alongside this README. The vendored `cf2.xml` is a **mesh-free reduction**:
  the single body + its explicit `<inertial>` are kept; all geometry, sites,
  actuators, and the upstream `<freejoint>` are stripped (Jaxterity drives
  dynamics from inertials — see `AGENTS/LIBRARIES.md`).

## Status

- ✅ Imports (`from_mjcf` + reconstructed floating base), simulates via
  `to_diagram()`. Free-fall golden committed (`golden_freefall.npz`); the
  thrust+moment wrench model is verified in `test/zoo/test_crazyflie.py`: hover
  thrust cancels gravity, thrust tilts with attitude (`m·g·sin θ` lateral),
  closed-loop hover holds altitude to <1 mm, and the dynamics jit/vmap.
- ⏳ **Uncalibrated.** No `calibrated.json` yet — `zoo.calibrated("crazyflie")`
  raises until a sysid recipe is run against real telemetry and committed.
- ✅ Four rotor speeds → wrench with the coefficients above, checked in
  `test/zoo/test_crazyflie.py` against the source's own thrust and torque
  formulae; `jaxterity.actuators.allocate` inverts it.
- ⏳ **Nominal rotor values, no motor lag.** The coefficients are the source's,
  not measured here; drag along the thrust axis is not modelled.
- ⏳ **No controller tuned for it.** The cascade of `jaxterity.flight` has been
  tuned and tested on the X500 only; a hover/trajectory NMPC is follow-on work,
  as is the STM32H7 deployment lane via Jaxility.
