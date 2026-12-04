# X500-class quadrotor (zoo reference robot)

A 2.06 kg development quadrotor of the Holybro X500 V2 class (about 500 mm
wheelbase, flown with the PX4 autopilot), driven by its four rotor speeds.
Every number is a simulation model's nominal value.

```python
from jaxterity import zoo
import jax.numpy as jnp

drone = zoo.load("x500")                  # floating-base free body (nq=7, nv=6)

f = zoo.x500.rotor_dynamics()             # f(state, rotor_speeds, wind), jit/vmap
state = jnp.array([0, 0, 1, 1, 0, 0, 0,   0, 0, 0, 0, 0, 0.0])  # level, at rest
speeds = zoo.x500.hover_rotor_speeds()    # four times 769.6 rad/s
dstate = f(state, speeds)                 # accelerations ≈ 0
dstate = f(state, speeds, jnp.array([3.0, 0.0, 0.0]))  # in a 3 m/s wind
```

- **Body:** one rigid body on a 6-DoF `FLOATING` base, its origin at the centre
  of mass. `state = [x y z, quat(w,x,y,z), v(3), ω(3)]`: position and velocity
  in world axes (m, m/s), the quaternion from body to world, the angular
  velocity in body axes (rad/s).
- **Axes:** body x forward, y left, z up, as the Crazyflie entry's. World axes
  are read as north, west, up, with gravity along −z.
- **Input:** the shaft speeds `[ω1, ω2, ω3, ω4]` in rad/s, non-negative.
  `rotor_dynamics` applies them as they are, with no lag and no bound;
  `rotor_drive()` is the speed lag as a block, and
  `jaxterity.actuators.allocate` bounds a commanded wrench and says what it
  clipped. `thrust_dynamics()` takes the lumped wrench
  `[thrust, Mx, My, Mz]` instead, without drag.
- **Wind:** the velocity of the air in world axes, m/s, zero when omitted. It
  enters through the rotor drag only.

## Flying it

```python
from jaxterity.flight import quadrotor_diagram, x500_airframe

diagram, blocks = quadrotor_diagram(x500_airframe(), position_setpoint=[1, 0, 0])
```

closes the cascade of `jaxterity.flight` around this entry, with full state
feedback and ideal rotors behind a speed lag.

## With motors, propellers and a battery

```python
from jaxterity.flight import quadrotor_system, x500_airframe
from jaxterity.zoo import x500

system = quadrotor_system(x500_airframe(), x500.propulsion(), x500.battery())
```

| quantity | value | from |
|---|---|---|
| propeller | 0.254 m; `C_T` 0.0662, `C_Q` 0.00417 | the coefficients that give `k_f`, `k_m` above at 1.225 kg/m³ |
| motor | 920 rpm/V, 0.142 Ω | maker's figures for a T-Motor MN2212 V2.0 KV920, as Jaxonomy's propulsion example quotes them |
| shaft inertia, supply resistance | 3.5e-5 kg·m², 0.02 Ω | illustrative |
| pack | 4 cells, 5 A·h, 0.015 Ω, RC 0.02 Ω and 500 F | illustrative |

On these the hover draws 17.6 A at 16.2 V from a full pack (285 W) and lasts
about 12.5 minutes down to 20 % charge. None of it was measured.

## Rotors

Numbered and turning as PX4's "Quadrotor x"
([airframe reference](https://docs.px4.io/main/en/airframes/airframe_reference.html));
spin is seen from above.

| index | PX4 motor | place | spin | hub x, y, z (m) |
|---|---|---|---|---|
| 0 | 1 | front right | counter-clockwise | 0.174, −0.174, 0.0581 |
| 1 | 2 | rear left | counter-clockwise | −0.174, 0.174, 0.0581 |
| 2 | 3 | front left | clockwise | 0.174, 0.174, 0.0581 |
| 3 | 4 | rear right | clockwise | −0.174, −0.174, 0.0581 |

Per rotor `T = k_f·ω²` and `Q = k_m·ω²`; the drag at each hub is `−c·ω·v⊥`,
`v⊥` being the hub's velocity relative to the air across the thrust axis.

## Parameters

| quantity | value | from |
|---|---|---|
| mass | 2.0643 kg | airframe link 2.0 + four rotor links of 0.01608 |
| inertia (x, y, z) | 0.02389, 0.02389, 0.04400 kg·m² | the five links composed about the centre of mass; each rotor at its azimuth-averaged inertia |
| hubs | ±0.174 m in x and y, 0.0581 m above the centre of mass | the rotor link poses |
| `k_f` | 8.54858e-06 N·s²/rad² | `motorConstant` |
| `k_m` | 1.3677728e-07 N·m·s²/rad² | `momentConstant` (0.016 m) × `k_f` |
| top speed | 1000 rad/s | `maxRotVelocity` |
| lag, up / down | 0.0125 / 0.025 s | `timeConstantUp` / `timeConstantDown` |
| drag `c` | 8.06428e-05 N per (rad/s) per (m/s) | `rotorDragCoefficient` |

At these values the four rotors hover at 769.6 rad/s each and give at most
34.2 N, 1.69 times the weight.

## PX4's frames

PX4 uses body forward-right-down and world north-east-down
([notation](https://docs.px4.io/main/en/contribute/notation.html)). Reading this
entry's world as north-west-up, both frames are a half turn about x away, so one
rule converts either way:

| quantity | PX4 from this entry |
|---|---|
| position, velocity, wind (world) | `(x, −y, −z)` |
| angular velocity, force, moment (body) | `(x, −y, −z)` |
| attitude quaternion (body to world) | `(w, x, −y, −z)` |
| rotor order and speeds | unchanged |

```python
import numpy as np

def px4_state(state):  # [p, quat, v, ω] either way: the map is its own inverse
    flip = np.array([1, -1, -1])
    return np.concatenate(
        [state[:3] * flip, state[3:7] * np.array([1, 1, -1, -1]),
         state[7:10] * flip, state[10:13] * flip]
    )
```

A log whose world frame is not aligned with this one needs the heading offset
applied as well.

## Source and licence

- **Source:** [`PX4/PX4-gazebo-models`](https://github.com/PX4/PX4-gazebo-models/tree/a15af9628536914ff7201c992fce5e3cb5d70db9/models),
  `models/x500_base/model.sdf` (masses, inertias, rotor places) and
  `models/x500/model.sdf` (motor model), at commit `a15af962`.
- **License:** BSD-3-Clause (© 2022 PX4 Autopilot for Drones); the upstream
  `LICENSE` is vendored beside this README. `x500.xml` is a **mesh-free
  reduction** to one rigid body; its header comment says what was removed.
- **Against the kit sheet:** Holybro gives the
  [X500 V2 kit](https://docs.holybro.com/drone-development-kit/px4-development-kit-x500v2)
  a 500 mm wheelbase, 2216 KV920 motors, 1045 propellers, a 4S battery and
  about 1 kg of payload. The model's motor-to-motor diagonal is 492 mm. The
  sheet gives no all-up weight, thrust or inertia, so the mass, inertia and
  rotor coefficients are not cross-checked against hardware.
- **PX4's allocator** is configured for this model with `CA_ROTOR*_KM` 0.05,
  about three times the model's 0.016 reaction-torque ratio. This entry uses the
  model's own value.

## Status

- ✅ Flown in simulation by the cascaded controller of `jaxterity.flight`
  (`test/flight/test_flight.py`): position steps, hover, a constant side force,
  large yaw turns.
- ✅ Imports (`from_mjcf` + reconstructed floating base), simulates via
  `to_diagram()`. Free-fall and hover goldens committed (`golden_freefall.npz`,
  `golden_hover.npz`); `test/zoo/test_x500.py` checks the inertials against the
  source links, hover speeds cancel gravity to 1e-9, stopped rotors are free
  fall, the rotor path equals the lumped wrench of the same speeds, wind acts
  through the drag, and the dynamics jit/vmap.
- ⏳ **Uncalibrated.** No `calibrated.json` — `zoo.calibrated("x500")` raises
  until a sysid recipe is run against real telemetry and committed. Nothing here
  was measured on a vehicle or compared with a flight.
- ⏳ **Not modelled:** inflow (thrust falling with climb speed), ground effect,
  blade flapping, the rolling moment of the discs in side flow, rotor
  gyroscopics, body drag, and the motors' idle speed (the source's PX4
  configuration idles them at 150 rad/s; here the lower bound is 0). Battery
  sag is modelled only with the electric propulsion above.
