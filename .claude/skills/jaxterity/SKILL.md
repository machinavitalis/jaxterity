# Jaxterity Skill

You are using Jaxterity, a JAX-native robotics stack for sim-to-silicon
deployment. This file is your operating manual. Read it before
suggesting any Jaxterity code.

## What Jaxterity does

Jaxterity takes a robot from URDF/MJCF to a calibrated simulation model
that matches real hardware telemetry, then hands that model to
Jaxility for deployment to embedded silicon. It is the robotics layer of a
larger JAX-native stack — for where it sits, what it imports, and what consumes
it, see `AGENTS/CONTEXT.md`.

## When to use Jaxterity

Use it when the user is:

- Importing a robot URDF or MJCF and wanting to simulate it in JAX.
- Calibrating a simulation model against real robot telemetry.
- Writing a controller (WBC, MPC, code-as-policies) for a robot.
- Preparing a calibrated model for embedded deployment (the handoff to
  Jaxility).
- Running parity diagnostics between a simulation and a real robot.

## When NOT to use Jaxterity

- **Pure simulation with no robotics structure.** Use Jaxonomy directly.
  Jaxterity is for things with joints, contacts, and actuators.
- **Training large policies (PPO, SAC, BC, diffusion, VLA).** Use K-Sim,
  RSL-RL, LeRobot, or another training library; expose a Jaxterity
  `Robot` as a Gymnax-compatible environment to the trainer.
- **Cross-compilation or embedded deployment.** That is Jaxility's
  job. Jaxterity produces the calibrated model; Jaxility produces
  the binary.
- **Pure rigid-body kinematics with no actuation or sysid.** Use PyRoki
  directly. Jaxterity layers on top.
- **General-purpose acausal modeling (HVAC, batteries, fluids).** Use
  Jaxonomy's `jaxonomy.acausal` directly.

## Decision tree for the typical workflow

When the user asks for help with Jaxterity, route through this tree
before writing code:

1. **Does the user have a URDF or MJCF in hand?**
   - Yes, URDF → `jaxterity.robot.from_urdf(path)`.
   - Yes, MJCF → `jaxterity.robot.from_mjcf(path)`.
   - No → Suggest starting with a reference robot from
     `jaxterity.zoo` (Cartpole, Crazyflie, SO-100, Berkeley Humanoid
     Lite). The zoo robots come with URDF, calibrated parameters, and
     a demo script.

2. **Does the user have telemetry from the real robot?**
   - Yes → Run the matching sysid recipe (see "Sysid recipes" below)
     to produce a `CalibratedRobot`.
   - No → Use the uncalibrated robot for simulation, but warn the user
     that sim-to-real parity is not guaranteed.

3. **What is the user trying to do with the (possibly calibrated) robot?**
   - Simulate a trajectory → `robot.to_diagram()`, then use
     Jaxonomy's `simulate()`.
   - Design a controller → Use the WBC primitives in
     `jaxterity.wbc` or the layered API in `jaxterity.policies`.
   - Train a policy → Expose the robot as a Gymnax env; hand to the
     user's training stack.
   - Deploy to hardware → Hand `robot.attestation_handle` to
     Jaxility.

4. **Is the user comparing simulation to real data?**
   - Use `jaxterity.diagnostics.parity_report(sim_traj, real_traj)`.

## Core API surface, in order of how often agents will use it

### Robot ingestion

```python
from jaxterity.robot import from_urdf, from_mjcf

robot = from_urdf("path/to/robot.urdf")
# robot is uncalibrated. Default actuators are IdealTorqueActuator
# per joint; default sensors are IdealEncoder per joint.
```

A file someone else uploaded is read by its bytes form, which reads nothing
outside the upload and refuses, as an `UploadError` with a `reason` and a
`place`, whatever would:

```python
from jaxterity.robot import from_mjcf_bytes, from_urdf_bytes, read_archive

members = read_archive(zip_bytes)  # or {"meshes/arm.stl": b"...", ...}
robot = from_mjcf_bytes(members["scene.xml"], members, filename="scene.xml")
robot = from_urdf_bytes(urdf_bytes, filename="arm.urdf")
```

As one block of a diagram, a robot is a `RobotBlock`: `tau` in (one force per
degree of freedom), `q` and `qd` out. A loader builds it from a document's
literals through the kind table in code, never a module path:

```python
from jaxterity.robot import KINDS, ROBOT_KIND, RobotBlock

block = RobotBlock(robot, q0=q0)                                  # in Python
build = KINDS[ROBOT_KIND].factory(lambda asset: store[asset])     # in a loader
block = build(asset=ref, format="urdf", filename="arm.urdf",
              parameter_names=["j1.damping"], parameter_values=[0.4])
```

### Attaching realistic actuators and sensors

```python
from jaxterity.actuators import DCMotorWithFriction
from jaxterity.sensors import IMU, JointEncoder

robot = robot.with_actuator(
    joint="shoulder_left",
    actuator=DCMotorWithFriction.uncalibrated(),
)
robot = robot.with_sensor(IMU.uncalibrated(mount="base_link"))
robot = robot.with_sensor(JointEncoder.uncalibrated(joint="shoulder_left"))
```

`with_actuator` and `with_sensor` return new robots; they do not
mutate.

### Loading telemetry

```python
from jaxterity.data import load_telemetry

telemetry = load_telemetry("path/to/recording.parquet")
# Validates schema, units, and frames at load time. Raises SchemaError
# on mismatch.
```

### System identification

```python
from jaxterity.sysid import actuator, inertial, full_body, contact

# Per-actuator fit from voltage-ramp telemetry:
result = actuator(telemetry, robot, actuator="DCMotorWithFriction:shoulder_left")
calibrated_robot = result.apply_to(robot)

# For full-body sysid:
result = full_body(telemetry, robot)
calibrated_robot = result.apply_to(robot)
```

All recipes return a `SysidResult` with fitted parameters, covariance,
residuals, warnings, and `apply_to(robot) -> Robot`. **Do not unpack
the result as a tuple.** It is not a tuple.

### Simulation

```python
import jaxonomy

diagram = calibrated_robot.to_diagram()
context = diagram.create_context()
results = jaxonomy.simulate(diagram, context, stop_time=5.0)
```

The diagram is a Jaxonomy `Diagram`; everything Jaxonomy can do with a
`Diagram` (autodiff, `fit_parameters`, `linearize`, `simulate_batch`)
works on a Jaxterity-produced diagram.

### Whole-body control

```python
from jaxterity.wbc import (
    PostureTask, EndEffectorTask, WBCSolver, solve_whole_body,
    contact_jacobian,
)

model = calibrated_robot.mjx_model()   # build once, reuse

# Tasks are frozen dataclasses; Cartesian tasks take closures over q so the
# kinematics recompute per tick. Weights set a soft hierarchy (10x weight
# ~ 10x tighter residual); there is no strict-priority cascade.
tasks = (
    PostureTask(name="home", q_desired=q_home, weight=0.1),
    EndEffectorTask(
        name="reach",
        pose_fn=lambda q: hand_position(model, q),          # (3,)
        jacobian_fn=lambda q: contact_jacobian(model, q, hand_body_id),
        x_desired=target_position_world,                     # frame: world
        weight=10.0,
    ),
)

# Kinematic solve: best qdd for the task stack.
qdd = WBCSolver(tasks=tasks).solve(q, qd, n_dof=model.nv)
tau = calibrated_robot.inverse_dynamics(q, qd, qdd)   # fixed-base torque command
hold = calibrated_robot.gravity_torque(q)             # the torque that holds q
# Both are rigid-body torques (damping included; friction loss and joint-limit
# forces, MuJoCo constraints, are not): use them inside the joint limits.

# Dynamics-consistent solve (floating base / contacts): qdd, contact
# forces, and realizable torques in one QP — see jaxterity.wbc.dynamics.
sol = solve_whole_body(model, q, qd, tasks, contacts=stance_contacts)
tau = sol.tau
```

### Flying a quadrotor

```python
import jaxonomy
from jaxterity.flight import quadrotor_diagram, x500_airframe

diagram, blocks = quadrotor_diagram(
    x500_airframe(), position_setpoint=[1.0, 0.0, 0.0], yaw_setpoint=0.5,
    wind=[2.0, 0.0, 0.0],                 # world frame, m/s
)
result = jaxonomy.simulate(
    diagram, diagram.create_context(), (0.0, 5.0),
    options=jaxonomy.SimulatorOptions(
        math_backend="jax", ode_solver_method="rk4",
        max_minor_step_size=1e-3, save_time_series=True,
    ),
    recorded_signals={"q": blocks.body.output_ports[0]},
)
q = result.outputs["q"]                   # [x, y, z, qw, qx, qy, qz] over time
```

- Loops: `PositionController` → `VelocityController` → `AttitudeController` →
  `RateController` → `ControlAllocator`, then `RotorDrive`, `RotorForce` and the
  robot. Rates are `LoopRates` (50, 50, 250, 1000 Hz); gains and bounds are each
  block's arguments, passed as `position=`, `velocity=`, `attitude=`, `rate=`
  dicts, and are dynamic parameters (`jax.jacfwd` goes through them).
- Change a setpoint, the wind or a disturbance force between runs through the
  matching block's `value` parameter; one diagram serves many flights.
- Conventions: world z up, body x forward and z along thrust, quaternion
  `(w, x, y, z)`. The X500's README converts to PX4's NED/FRD.
- Another quadrotor is an `Airframe` (single floating body at its centre of
  mass, `Rotors`, mass, principal inertia, lag, drag). Retune the gains.
- Full state feedback on a nominal model: no estimator, no ground, not checked
  against flight (see `KNOWN_GAPS.md`).

With motors, propellers and a battery in the loop, build the electric system
instead (same cascade, `network=True` flies Jaxonomy's compiled units, which
need the `bdf` solver and are slow):

```python
from jaxterity.flight import quadrotor_system, x500_airframe
from jaxterity.zoo import x500

system = quadrotor_system(
    x500_airframe(), x500.propulsion(), x500.battery(),
    position_setpoint=[1.0, 0.0, 0.0], soc0=0.9,
)
result = jaxonomy.simulate(
    system.diagram, system.context(), (0.0, 5.0), options=options,
    recorded_signals={"soc": system.propulsion.output_ports[1],
                      "current": system.propulsion.output_ports[3]},
)
```

`hover_point` and `hover_endurance` give the hover current and endurance without
simulating.

The pack ends: over its last 0.1 % of charge (`soc` under 0.001) it delivers a
falling share of the commanded current, and at zero none. `soc` never reads below
0, the shafts coast, and the vehicle comes down; the voltage then reads the rested
curve at zero charge. There is no low-voltage cut-off, and a mission's
`battery_reserve` is not an estimate of the energy to get home.

To place the vehicle's parts in your own `DiagramBuilder`, add the loops with
`add_cascade(builder, airframe, rates=..., position=..., velocity=...,
attitude=..., rate=...)` and connect them with `wire_cascade(builder, cascade,
position_setpoint=..., yaw_setpoint=..., q=..., qd=...)`, each argument an
output port. `cascade.allocator.output_ports[0]` is then the rotor speed
command (rad/s), for a `SpeedController` or a `RotorDrive`; with
`reset_input=True` also connect `cascade.velocity.input_ports[3]` and
`cascade.rate.input_ports[2]`.

Pass `wind=Wind(...)` for shear, Dryden turbulence and a gust (ground is world
`z = 0`, so hover above it), and take each run's context from its key:

```python
import jax
from jaxterity.flight import Gust, Wind

system = quadrotor_system(
    x500_airframe(), x500.propulsion(), x500.battery(),
    position_setpoint=[0.0, 0.0, 10.0], q0=[0, 0, 10.0, 1, 0, 0, 0],
    wind=Wind(speed=5.0, from_direction=0.8, gust=Gust(3.0, start_time=5.0)),
)
context = system.context(jax.random.PRNGKey(seed))
```

To `vmap` over keys, build the contexts first and stack them
(`jax.tree.map(lambda *x: jnp.stack(x), *contexts)`); record inside `jit` with
`ResultsMode.fixed_interval` and `postprocess=False`.

Pass `sensors=SensorSettings(...)` to fly on what the IMU, magnetometer, GNSS
and barometer measure, through a Kalman filter. The estimate and its covariance
are `system.navigation.estimator.output_ports[0]` and `[1]`; the true state
stays on `system.body` for scoring. Every sensor's noise comes from the
context's key:

```python
from jaxterity.flight import SensorSettings

system = quadrotor_system(
    x500_airframe(), x500.propulsion(), x500.battery(),
    position_setpoint=[0.0, 0.0, 10.0], q0=[0, 0, 10.0, 1, 0, 0, 0],
    sensors=SensorSettings(gnss_dropouts=[(10.0, 15.0)]),
)
context = system.context(jax.random.PRNGKey(seed))
```

Pass `mission=Mission(...)` and the same builder flies from the ground and back:
arm, take off, waypoints (relative to home, `q0`), return, land, with failsafes
for a charge under `battery_reserve`, a GNSS fix lost for `gnss_hold_after`
(hold, then land after `gnss_land_after`) and, while flying the waypoints, the
geofence. `q0` must be on the ground (`z = 0`). The defaults are
illustrative. `system.transitions(result.context)` lists every change:

```python
from jaxterity.flight import Mission

system = quadrotor_system(
    x500_airframe(), x500.propulsion(), x500.battery(),
    mission=Mission(waypoints=((20.0, 0.0, 10.0),)),
    sensors=SensorSettings(), wind=Wind(speed=5.0, from_direction=0.8),
)
result = jaxonomy.simulate(
    system.diagram, system.context(jax.random.PRNGKey(seed)), (0.0, 45.0),
    options=SimulatorOptions(math_backend="jax", ode_solver_method="rk4",
                             max_minor_step_size=1e-3, max_major_steps=45_010),
)
for entry in system.transitions(result.context):
    print(entry.time_ns / 1e9, entry.source.name, entry.dest.name,
          entry.cause.name)
```

The manager, guidance and ground are `system.manager`, `system.guidance` and
`system.ground`; the notebooks `examples/quadrotor_part_*.ipynb` walk through a
mission in wind and two failures. Simulation only.

The mission can also lose its command link, and be terminated:

```python
from jaxterity.flight import LinkLossAction

system = quadrotor_system(
    x500_airframe(), x500.propulsion(), x500.battery(),
    mission=Mission(link_loss_after=5.0, link_loss_action=LinkLossAction.RETURN),
    link_dropouts=[(12.0, float("inf"))],   # (start, end) windows, s
    terminate_at=float("inf"),              # wired; set per context
)
```

The link follows PX4's data-link-loss failsafe (`COM_DL_LOSS_T`, `NAV_DLL_ACT`;
none by default): what was started is not undone when the link returns, and with
an action set it does not take off without the link. A terminated flight has its
rotors commanded to zero and never arms again. `system.commands` holds
`link_dropouts` and `terminate_at` as parameters, to vary per context. With your
own signals, build `FlightEvents` and `flight_state_machine` with
`link_input=True` / `terminate_input=True`: the new ports come after the others.
The mode table is in `help(jaxterity.flight.mission)`.

To study a flight many ways, build it once and set the conditions on a context:
`system.with_conditions(context, wind_speed=..., wind_from=..., payload=...,
soc=...)` returns a context with the wind's speed (m/s) and bearing (rad), the
mass carried (kg, a point mass at the centre of mass) and the start charge
changed, and it traces, so `vmap` and `grad` run over them. The turbulence and
a gust follow the wind speed; setting the shear block's `speed` by hand does not
move them. Build one context for the key, then set inside the function:

```python
context = system.context(jax.random.PRNGKey(0))      # once, outside

def landing_error(speed, payload, soc):
    moved = system.with_conditions(
        context, wind_speed=speed, payload=payload, soc=soc)
    result = jaxonomy.simulate(system.diagram, moved, (0.0, 45.0), options=options)
    return result.context[system.body.system_id].continuous_state[:2]

errors = jax.jit(jax.vmap(landing_error))(speeds, payloads, charges)
```

The controllers stay designed for the bare airframe. A diagram of your own takes
`set_wind(context, blocks, wind, ...)`, `set_soc(context, propulsion, soc)` and
`set_flying_mass(context, body, mass, ground=..., truth=...)`; what is fixed at
build, and a gradient across a mode change, are in `KNOWN_GAPS.md`.

The random streams vary the same way: `with_conditions(context,
gust_key=..., sensor_key=...)` sets the turbulence's gusts and every sensor's
noise from a key, traced or not, so each member of a `vmap` over seeds flies
the flight `system.context(jax.random.PRNGKey(seed))` gives:

```python
def member(seed, payload):
    key = jax.random.PRNGKey(seed)
    moved = system.with_conditions(
        context, payload=payload, gust_key=key, sensor_key=key)
    result = jaxonomy.simulate(system.diagram, moved, (0.0, 45.0), options=options)
    return result.context[system.body.system_id].continuous_state[:2]

errors = jax.jit(jax.vmap(member))(jnp.arange(64), payloads)
```

A diagram of your own takes `seed_turbulence(context, wind_blocks.turbulence,
key)` and `seed_sensors(context, navigation_blocks, key)`.

#### Calibrating a multirotor from its flight

`sysid.MultirotorRecipe(airframe, propulsion, battery)` is a sysid recipe,
`(telemetry, robot, hints) -> SysidResult`, over `data.MultirotorTelemetry`. It
fits thrust and torque constants, motor inertia, rotor drag, the three
inertias and pack resistance from one flight; mass is an input
(`hints={"mass": ...}`).

```python
import jax
from jaxterity.calibrate import (
    multirotor_prediction_error, simulate_identification_flight,
)
from jaxterity.flight import validation_plan, x500_airframe
from jaxterity.sysid import MultirotorRecipe, fitted_multirotor
from jaxterity.zoo import x500

airframe, unit, pack = x500_airframe(), x500.propulsion(), x500.battery()
flight = simulate_identification_flight(airframe, unit, pack,
                                        key=jax.random.PRNGKey(0))
result = MultirotorRecipe(airframe, unit, pack)(flight, airframe.robot)
print(result.fitted, result.interval(0.95), result.warnings)

model = fitted_multirotor(result, airframe, unit, pack)
held = simulate_identification_flight(airframe, unit, pack,
                                      plan=validation_plan(),
                                      key=jax.random.PRNGKey(1))
print(multirotor_prediction_error(held, *model))
```

- Pass `plant=`, `plant_propulsion=`, `plant_battery=` to fly a vehicle whose
  true values differ from the one the controllers use.
- `identification_plan()` is flown in one flight mode and needs room and a
  charged pack near sea level (its docstring has the bounds).
  `recipe.by_segment(telemetry, robot, plan.segments)` says what each
  manoeuvre informs.
- A real log:
  `calibrate.px4_telemetry(calibrate.read_ulog("flight.ulg"), span=(t0, t1))`
  (`[ulog]` extra), `span` cropping to the flight, in seconds from the log's
  first IMU sample. Log with PX4's high-rate profile (`SDLOG_PROFILE`): the
  default has `esc_status` at 10 Hz and 50 Hz is the floor (100 Hz for winding
  currents). `esc_current` is used only with `winding_current=True`;
  without winding currents the torque constant, motor inertia and yaw inertia
  are not fitted, and `result.warnings` says so. Without ESC rpm only the pack
  resistance is.
- Read `result.warnings` and `result.identifiability` before using a value: a
  residual too large for the model (wrong motor order, units, time alignment,
  wind) is a warning, and the intervals do not cover it. A wrong rpm scale
  (pole count) is not detected.
- `fitted_multirotor` gives the vehicle the mass the fit was made with
  (`hints["mass"]`).
- It recovers planted values in simulation. No real vehicle has been
  calibrated with it, and the importer has not met a real log (see
  `KNOWN_GAPS.md`).

### Layered code-as-policies API

```python
from jaxterity.policies import S1, S2, S3, S4

# S1 — high-level
policy = S1(robot=calibrated_robot)
policy.pick(object_handle, pose=target_pose)

# S4 — raw torque
policy = S4(robot=calibrated_robot)
policy.apply_torque(joint="shoulder_left", tau=0.5)
```

Lower layers are always accessible from higher layers as escape
hatches. Reach for the highest layer that does the job.

### Deployment handoff

```python
# Hand the attestation handle to Jaxility:
handle = calibrated_robot.attestation_handle
# handle is a stable content hash; see Jaxility's SKILL.md for
# how to consume it.
```

## Frame and unit discipline

This is the single most common failure mode in robotics code. Watch
for it:

- **Every pose, velocity, force, and wrench carries an explicit `Frame`.**
  If you write `pos = jnp.array([1.0, 2.0, 3.0])` in Jaxterity code and
  hand it to a public API, you have a bug. Wrap it as
  `FramedQuantity(Position(pos), frame=Frame("world"))`.
- **SI units throughout.** Radians, meters, seconds, kilograms,
  newtons, pascals, kelvins, amperes. Telemetry loaders convert at
  the boundary. If you find yourself multiplying by `np.pi/180` inside
  Jaxterity code, you have a bug — the conversion should have happened
  at load time.

The error messages from `FrameError` and `UnitError` are structured and
should tell you how to fix the issue. Read them carefully before
guessing.

## Naming conventions

Match the field's standard usage:

- `q`, `qd`, `qdd` — joint positions, velocities, accelerations.
- `tau` — joint torques.
- `T_target_source` — transform from `source` frame to `target` frame.
  `T_world_body @ p_body = p_world`.
- `J` — Jacobian. `J_lin`, `J_ang` for linear and angular parts.
- `wrench`, `twist` — force-torque and linear-angular velocity pairs.
- `com`, `I` (yes, capital I) — center of mass and inertia tensor.

These names will look unpythonic. They are correct. Do not rename them
to `joint_positions`, `joint_velocities`, etc. — the names match the
literature and the rest of the robotics ecosystem.

## What you must NOT do

- **Re-implement physics.** Jaxterity wraps MJX (forward kinematics,
  forward dynamics, contact, collision). Do not write your own forward
  dynamics, contact solver, or Featherstone implementation. (PyRoki is
  reserved for a future IK use case — not currently wrapped; it is not on
  PyPI, so install it from source if you need it.)
- **Treat `SysidResult` as a tuple.** Always use `result.apply_to(robot)`
  or access named fields.
- **Mutate a `Robot`.** Always return a new one (`robot.with_...`).
- **Compare simulated and real trajectories without a parity report.**
  Use `parity_report`: RMS and peak error per signal, and with `time=`,
  `bands=` (and `sim_time=` for a model on its own time base) each signal's
  error against its band and the first time it leaves it. It names a likely
  culprit parameter only when you pass `sensitivities=` (the parameter
  Jacobian of each compared signal); it does not compute them.
- **Bypass the attestation handle for deployment.** Jaxility
  will refuse a `CalibratedRobot` without a valid handle.
- **Use bare arrays for poses on public APIs.** Use `FramedQuantity`.
- **Use degrees, RPM, or imperial units anywhere except in telemetry
  loaders.**

## Reference robots in the zoo

Each comes with URDF, calibrated parameters, telemetry, and a demo
script. When a user wants a starting point, point them at the closest
match:

| Robot                       | Use when…                                  |
|-----------------------------|--------------------------------------------|
| `jaxterity.zoo.cartpole`    | Learning the workflow; minimum viable demo |
| `jaxterity.zoo.crazyflie`   | Quadrotor / aerial; floating-base body + thrust-wrench model (`thrust_dynamics`) or four rotor speeds (`rotor_dynamics`, `hover_rotor_speeds`, `rotors`), NMPC, STM32-class chip |
| `jaxterity.zoo.x500`        | 2 kg PX4-class quadrotor (Holybro X500 V2 class) driven by four rotor speeds: `rotor_dynamics()` is `f(state, rotor_speeds, wind)`, `hover_rotor_speeds()`, `rotors()`, `rotor_drive()`; nominal values, uncalibrated; PX4 frame conversion in its README |
| `jaxterity.zoo.so100`       | 6-DoF manipulator, LeRobot ecosystem       |
| `jaxterity.zoo.unitree_g1` | Bipedal humanoid (29-DoF); `load(floating_base=True)` for a free base, WBC, Cortex-A class chip |

## Sysid recipes — quick reference

| Recipe                  | Telemetry needed                           | Identifies                          |
|-------------------------|--------------------------------------------|-------------------------------------|
| `sysid.actuator`        | Voltage-command + position response        | Motor model (Ks, Kv, Ka, friction)  |
| `sysid.inertial`        | Chirp excitation + mocap                   | Link masses, COMs, inertia tensors  |
| `sysid.full_body`       | Joint trajectory (no mocap required)       | Full kinematic parameter set        |
| `sysid.contact`         | Impact data (force/torque + position)      | Friction coefficients, stiffness    |
| `sysid.MultirotorRecipe` | A multirotor's identification flight      | Rotor constants, motor, drag, inertias, pack resistance |

Each recipe documents its required telemetry schema in its docstring.
Read the docstring before calling.

## Picking a block: the library is a recipe library

Each block carries its identifiable parameters, the capture protocol that
identifies them (`block.sysid_protocol`), and a `validate()` that scores a
trace. Choosing the right block is therefore choosing the right *experiment*,
which is why the table below is organized by what you have, not by what the
part is called. **Everything in this table is sim-tier** — the models and
fitters are exercised against synthetic traces only (see `KNOWN_GAPS.md`
§Calibrated actuator / sensor libraries).

| You have | Use | It identifies |
|---|---|---|
| A geared joint, one encoder | `HarmonicDrive` | Ratio, direction efficiency, velocity-domain backlash proxy |
| A geared joint, motor **and** joint encoders | `PositionalBacklash` | True angular play + mesh stiffness (`lost_motion` cross-checks it model-free) |
| Torque + speed on both sides, both power directions | `Gearbox` | `η_f`, `η_b` (the reciprocal one — back-driving costs *more*), load-independent loss |
| A belt axis that rings | `BeltDrive` | Pulley ratio, belt stiffness/damping (`belt_resonance_hz` tells you where to chirp) |
| A screw axis | `LeadScrew` | Lead kinematics, two-quadrant efficiency; `is_backdrivable` answers from geometry |
| A low-ratio BLDC leg joint | `QuasiDirectDrive` | N²-reflected inertia, the speed-collapsing torque envelope |
| An open-loop stepper | `Stepper` | Holding/detent torque, speed droop; `pull_out_margin` is the number to plan against |
| A pneumatic cylinder | `PneumaticCylinder` | Valve conductance, critical ratio, dead volumes |
| A multirotor motor whose ESC reports rpm | `RotorDrive` | Spin-up and spin-down time constants, top speed (`RotorSpeedTelemetry`; rotor geometry and `k_f`/`k_m` live in `Rotors`) |
| A current reading you are turning into torque | `CurrentSense` | Gain, offset, bandwidth, quantization — before they become a wrong `K_t` |
| A GNSS receiver | `GNSS` | White noise of position and velocity from a still log (`GNSSTelemetry`); latency and dropout windows are yours to set |
| A barometric altimeter | `Barometer` | White noise from a still log (`BarometerTelemetry`); it reads altitude, not pressure |
| A servo reporting whole-degree temperatures | `TemperatureSensor` | Offset, sensor lag, step — and `quantization_floor` says what a fit *cannot* resolve |
| A bus between controller and joint | `BusChannel` | Latency, jitter, drop rate (`phase_lag_deg`: 5 ms at 10 Hz is 18° a fit will call damping) |

`GNSS` and `Barometer` add their noise in the forward model (the IMU and the
other transducers keep it as metadata). Give them the run's key to repeat a run:

```python
import jax
from jaxterity.sensors import GNSS, Barometer

key = jax.random.PRNGKey(7)  # the run's seed
gnss = GNSS(dt=0.1, noise_std_position=(0.8, 0.8, 1.5), noise_std_velocity=0.1,
            latency_s=0.1, dropouts=[(10.0, 15.0)], key=key)  # your receiver's numbers
baro = Barometer(dt=0.02, noise_std=0.2, bias_walk=0.01, key=key)
# inputs: world position and velocity (GNSS), altitude (Barometer)
```

Two **networks** rather than devices, built on Jaxonomy's acausal layer
(`pip install 'jaxterity[acausal]'`):

```python
from jaxterity.physics import PowerTree, LEKIWI_POWER_TREE, dc_solve

# Closed-form DC operating point — fast enough for a duty study.
sol = dc_solve(LEKIWI_POWER_TREE, {"shoulder_pan": 1.5, "wrist_roll": 1.5})
# The electrically farthest servo sees the lowest voltage at equal current:
sol.load_voltage["wrist_roll"] < sol.load_voltage["shoulder_pan"]  # True

tree = PowerTree.build(LEKIWI_POWER_TREE)  # the compiled acausal system
```

- `jaxterity.physics.power_tree` — pack (SoC-dependent OCV, `CellAging`),
  per-branch harness resistance, DC-DC rails, charger. Use `dc_solve` for a
  duty study; build the network when you need the transient. It identifies the
  *sum* `R0 + R1 + R_main` from a rail trace and refuses to split it.
- `jaxterity.physics.thermal_network` — two-node winding/housing per servo,
  driver nodes, inter-servo conduction. `steady_state_temperatures` is the
  closed-form path; `fit_two_node` needs *both* nodes measured.

And three things that shape a plan rather than a model:

- `jaxterity.physics.compliance` — `zmp_margins(..., suspension=...)` subtracts
  the base tilt from a tip-over margin; `fit_coast_down` gets rolling
  resistance from one coast.
- `jaxterity.aging` — fit friction/backlash growth from a unit's re-fit
  history, project to a threshold, replay as a `DriftChannel`.
- `design_probe(..., stability=StabilityConstraint(base=...))` — the Fisher
  ascent, constrained to stay inside the tip-over floor.

## Object grounding — identify what the robot is holding

A camera cannot see a held object's mass or centre of mass; the arm's own
joint telemetry can (the calibrated arm is the force scale). Sim-tier today
(C-120) — the loopback proves recovery; a real capture replays through
`ReplayLink`.

```python
from jaxterity import zoo
from jaxterity.objects import (
    RigidPayload, PayloadLoopbackLink, identify_payload,
    payload_identifiability,
)

robot = zoo.calibrated("so100")
ball = RigidPayload(attach_link="gripper_frame_link", mass=0.1)  # prior

# 1. ALWAYS check the probe first — a quasi-static probe cannot excite
#    what you are asking for, and the report says so before anything moves.
report = payload_identifiability(robot, ball)          # default coast probe
report.raise_if_unidentifiable("payload probe")

# 2. Fit. fitted keys are leaf-shaped ("payload.mass", "payload.com");
#    covariance/warnings are per component ("payload.com[0]", ...).
link = PayloadLoopbackLink(robot, ball, true_mass=0.15)  # or ReplayLink(capture)
result = identify_payload(robot, link, ball)
result.interval()                                       # per-component CIs

# 3. Per-object attested twin: same arm + different object = different handle.
from jaxterity.twin import so101_twin
twin = so101_twin("SN-001").with_payload(ball, result)
```

Fit subsets honestly: `fit=("mass",)` when the articulation cannot see the
CoM (low-DOF robots), `fit=("mass", "com", "inertia_diag")` only with a rich
probe. `RigidPayload` priors are the LM start *and* the linearization point —
a zero prior mass is refused. The grasp is a rigid weld (no compliance
model); see `KNOWN_GAPS.md` §Object-side identification.

Let the robot *choose* its probe (differentiable experiment design, C-121):

```python
from jaxterity.objects import design_probe, probe_information

probe = design_probe(robot, ball)               # D-optimal ascent, in-limits
# probe -> fit -> next probe: target what the last fit left widest
probe2 = design_probe(robot, ball, prior_covariance=result.covariance)
probe_information(robot, ball, probe)           # rank candidate probes
```

Local ascent over coast probes only (pose + kick — not torque trajectories);
deterministic; second-order autodiff makes it minutes-scale on 6-DOF arms.

Contact parameters from toss/squeeze probes (C-122 — smooth/event path,
no MJX contact-solver gradients):

```python
from jaxterity.objects import identify_restitution, identify_squeeze

r = identify_restitution(impact_times)       # e (+ drop height if unknown)
s = identify_squeeze(deform, rate, force)    # k (N/m), c (N·s/m²)
```

Both refuse under-determined records by name (one impact can't pin two
parameters; a quasi-static squeeze can't resolve damping) and pin
unphysical fits at their bounds (0 ≤ e ≤ 1, k/c ≥ 0).

### Seed the fit with what the object *looks* like (C-132)

Inertial identification has bad local minima; a vision model's guess is the
cheapest way out. Declare it, and the fit records that you did:

```python
from jaxterity.objects import SemanticPrior

prior = SemanticPrior.from_material(          # or explicit mass_kg=(lo, hi)
    "small plastic tote, ~10x8x6 cm", "plastic", (0.10, 0.08, 0.06),
    source="vlm/claude-opus-5", confidence=0.6,
)
result = identify_payload(robot, link, ball, prior=prior)
result.recipe_name          # "objects.payload+semantic_prior" — declared
result.warnings             # the prior's label/source/bracket, and any pin
```

A parameter that ends pinned to a prior bound is named as such: that value is
the guess, not the measurement. Widen the bracket rather than lowering
`confidence` — the bracket is what actually bounds the search.

### Enroll an object before committing to it (C-132)

The whole arc — perceive, vet the probe under the prior's *worst case*, heft,
weld the object onto the twin, then vet the technique on the loaded unit:

```python
from jaxterity.checkup.stability import LEKIWI_BASE, StabilityConstraint
from jaxterity.objects import enroll_object
from jaxterity.oracle import hold_plan
from jaxterity.selfcheck import SafetyEnvelope

TUCKED = (0.0, -1.2, -0.8, 0.0, 0.0, 0.0)     # declare a pose with margin
enrollment = enroll_object(
    twin, link, ball, prior,
    techniques=[hold_plan("gentle", twin, [0.05] * 6, n_steps=30, dt=0.005,
                          q0=TUCKED),
                hold_plan("brisk", twin, [0.3] * 6, n_steps=30, dt=0.005,
                          q0=TUCKED)],
    envelope=SafetyEnvelope(temp_ceiling_k=343.15, bus_floor_v=11.0),
    stability=StabilityConstraint(base=LEKIWI_BASE), pose_rad=TUCKED,
)
enrollment.technique          # the vetted way to do the job
enrollment.twin_handle        # loaded unit != empty unit
```

`enroll_object` **refuses** (raises) when no probe clears the tip-over floor
under the prior's heaviest object — re-pose, don't probe slower (speed moves
the margin under 1 mm from a tucked pose; the pose moves it tens of mm).
Worked end to end in `examples/scene_enrollment_lekiwi.py`.

## A physical unit's life — checkup to drift alert

One unit (serial `LK-0001`, an SO-101 arm on a LeKiwi base) from its captures to
a drift alert, with no hand code between the calls. Every line runs
from a checkout on the committed real captures (`test/calibrate/data/lekiwi/`);
`examples/unit_life_so101.py` does the same end to end, with a log replayed
against a model. A capture is a replay of a file: nothing drives a servo bus.

```python
import json, pathlib, tempfile
from jaxterity import zoo
from jaxterity.calibrate import compare_fits, load_commanded_capture
from jaxterity.checkup import (CheckupReport, CheckupStore, build_capture_plan,
                               carried_forward, run_checkup)
from jaxterity.checkup.stability import LEKIWI_BASE
from jaxterity.twin import lekiwi_twin, twin_staleness

d = pathlib.Path("test/calibrate/data/lekiwi")
cal = d / "calibration_final.json"
joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
robot = zoo.load("so100")                      # the frictionless baseline the checkup fits on

# 1. Plan the captures: tip-over-vetted amplitudes and the 95 % interval each will give.
home = {"shoulder_pan": 1.916, "shoulder_lift": -0.8311, "elbow_flex": -1.5417}
plan = build_capture_plan(robot, str(cal), serial="LK-0001", base=LEKIWI_BASE, pose_rad=home)
widths = plan.entries[0].predicted_half_width  # {"<joint>.damping": ..., "<joint>.friction": ...}

# 2. Check the unit up against YOUR pass line, on the held-out tail and a second capture.
card = run_checkup([d / f"commanded_{j}.json" for j in joints], serial="LK-0001",
                   calibration=cal, battery_trace=d / "aggregate_load_trace.json",
                   requirement=0.10,           # held-out torque-error reduction, per joint or one for all
                   validation=[d / "validation_shoulder_pan.json", d / "validation_elbow_flex.json"])
assert card.passed                             # gates "held-out" and "second-capture" per joint
store = CheckupStore(tempfile.mkdtemp())       # serial-keyed, append-only
store.save(card)

# 3. Bind the fit to the unit: its twin, and a handle over serial + robot + battery fit.
unit = card.twin()                             # unit.serial == "LK-0001"
handle = card.unit_handle                      # two serials, two handles

# 4. Compare a log with a model: parity_report(model, log, time=log.t, sim_time=model_t,
#    bands={"q": ..., "qd": ...}, dwell=0.25).first_exceedance names when they part, per
#    signal; the loader keeps the servo's speed (load_commanded_capture(...).qd_measured).

# 5. Recalibrate from new captures, review both fits on the same window, keep the old one.
new = run_checkup([d / "validation_shoulder_pan.json", d / "validation_elbow_flex.json"],
                  serial="LK-0001", calibration=cal)
standing = card.apply_to(robot)
field = load_commanded_capture(d / "validation_shoulder_pan.json", standing, calibration=cal)
review = compare_fits(standing, {"old": card, "new": new}, field)   # last 30 %, same window
print(review.summary())                        # each fit's error per joint, and the better one
store.save(new)                                # run 1 stays as it was
recal = new.apply_to(robot, previous=card)     # what `new` could not identify keeps the old value
print(new.unidentified(), carried_forward(recal))   # ('elbow_flex.friction',) and where it came from
# zoo.recalibrate(name, captures, recipe="closed_loop") keeps the fit it replaces, under its handle.

# 6. Is an earlier verdict (made on the reference twin) still current for this unit?
reference = lekiwi_twin("LK-0001")
status = twin_staleness(reference.attestation_handle, unit, history=[reference], rtol=1e-3)
print(status.summary())                        # identity changed, nothing moved beyond 0.1 %

# 7. Drift with an alert that knows a pose from wear (the committed pair: one protocol, twice).
pair = CheckupStore(tempfile.mkdtemp())
for s in ("a", "b"):
    pair.save(CheckupReport.from_dict(json.loads(
        pathlib.Path(f"test/checkup/data/lk0001_v2_session_{s}.json").read_text())))
for alert in pair.alerts("LK-0001", {"damping": 0.30}, calibration=cal):
    print(alert.summary())                     # shoulder_pan +229 %: follows the pose, not wear
```

A fit is also judged by replaying a log through the unit's twin: the log's servo
effort drives the joint open loop, and position and velocity are held to a band.
The torque fit and that replay can disagree, so a fit for a replay-judged twin
is fitted to the replay, with the K_t and offset the replay uses held:

```python
from jaxterity.calibrate import identify_simulation_error, identify_closed_loop, replay_parity
row = next(j for j in card.joints if j.joint == "shoulder_pan")   # the replay's K_t, offset
calibration = {"K_t": row.K_t, "load_offset": row.load_offset}
torque = identify_closed_loop(robot, field)                       # lowest torque error
replay = identify_simulation_error(standing, field, **calibration) # fitted to the replay
for fit in (torque, replay):
    print(replay_parity(fit.apply_to(standing), field, **calibration).within_band())
print(replay.residuals["replay_rms_q"], replay.residuals["held_out_rms_fitted"])  # both errors
```

On this log the torque fit leaves the position band within a second and the
replay fit never leaves either band, at a higher held-out torque error; each
fit's result says both. The replay locks the other joints at the log's pose.

A gravity-loaded joint (the elbow, the shoulder lift) holds a large torque its
servo's duty proxy shows poorly, so an offset fitted at one pose is wrong at
another and the replay drifts. Give the checkup, the fits and the replay the
model's own gravity torque at each logged pose, and replay a row in its mode:

```python
elbow_card = run_checkup([d / "commanded_elbow_flex.json"], serial="LK-0001",
                         calibration=cal, gravity="model")
row = elbow_card.joints[0]                      # row.gravity == "model"
calibration = {"K_t": row.K_t, "load_offset": row.load_offset, "gravity": row.gravity}
twin = elbow_card.apply_to(robot)
elbow = load_commanded_capture(d / "validation_elbow_flex.json", twin, calibration=cal)
replay = identify_simulation_error(twin, elbow, **calibration)
print(replay_parity(replay.apply_to(twin), elbow, **calibration).within_band())  # both True
```

On the elbow's field log every fit stays inside its bands this way; with the
proxy carrying the gravity every fit leaves the position band at 0.26 s. A
row's `K_t` and offset replay only in the mode they were fitted in, and a fit
that holds a non-positive friction channel says so in `fit.warnings`.

8. **A prior on a new unit's friction**: `identify_closed_loop(robot, capture,
   prior=GaussianPrior(keys, mean, covariance))` (`jaxterity.calibrate`) fits
   the joint's damping and friction as the Gaussian posterior given the capture,
   e.g. with a prior pooled from earlier fits of the same model; a vague prior
   leaves the fit as it was. Checked on simulated units only
   (`calibrate.simulate_commanded_capture`).

What the checkup does not measure: thermal parameters (the twin keeps the
representative defaults) and backlash on the card. The predicted widths do not
predict bias: where the noise is large against a joint's torque signal the fit
reads low and spreads less than predicted (see `checkup.predicted_half_width`).

## The oracle — ask this unit's physics a question (C-130)

MPC simulates to choose; the gate simulates to permit; the oracle simulates to
**answer**. Use it when a planner needs a number ("do I overheat holding this
for the next minute?", "which of these keeps the most tip-over margin?"):

```python
from jaxterity.oracle import hold_plan, simulate_plan, what_if
from jaxterity.selfcheck import SafetyEnvelope
from jaxterity.checkup.stability import LEKIWI_BASE

plan = hold_plan("carry it", twin, [0.4] * twin.n_servos, n_steps=100, dt=0.005)
answer = simulate_plan(twin, plan, SafetyEnvelope(temp_ceiling_k=343.15),
                       base=LEKIWI_BASE, n_draws=16)
answer.outcome             # worst case over the posterior: pass/derate/veto
answer.pass_fraction       # how much of that is *uncertainty*, not physics
answer.margin("tip_over")  # per-constraint band: worst, median, [lo, hi]

best = what_if(twin, [plan_a, plan_b], envelope, base=LEKIWI_BASE).best
```

Read both numbers. A veto at `pass_fraction ≈ 0` is physics; a veto at
`pass_fraction ≈ 0.5` means this unit's fit is too loose to tell — measure
before you derate. A twin with no attached fit covariance reports a zero-width
band and says so; a `dt` too coarse for the fixed-step integrator raises rather
than returning a margin computed from `nan` (a moving arm wants `dt <= 0.01`).

## Runtime assurance — the reflex (C-129)

`preflight` and `SafetyMonitor` decide *whether* a command may run.
`ReflexController` decides *what actually reaches the actuators*, every tick,
from the same declared envelope:

```python
from jaxterity.selfcheck import ReflexController, SafetyMonitor, SimplexSwitch

reflex = ReflexController(twin, envelope)
decision = reflex.filter(q, qd, T, policy_tau)   # clamp any policy's command
decision.tau, decision.binding_constraint, decision.engaged

switch = SimplexSwitch(SafetyMonitor(twin, envelope), reflex)
step = switch.step(prediction, q, qd, T, policy_tau)
step.mode        # "pass" | "derate" | "reflex" (userland dropped, brake wins)
```

Build both from the *same* `Twin` — `SimplexSwitch` refuses a monitor and a
reflex bound to different unit versions. Check `decision.feasible`: when a stop
needs more braking torque than the thermal budget allows, the stop wins by
declared priority and the decision names the row that yielded. No WCET has been
measured (see `KNOWN_GAPS.md` §Per-unit twin).

## MCP tools available

Exposed by `jaxterity mcp serve` (the `[mcp]` extra). Handles are created once
and referenced by id (ADR-008), so artifacts are not re-passed per call:

- **Layered API** — `create_robot_handle(robot_name, q0) -> "@<hash>"`,
  `list_handles`, `release_handle`, `clear_registry`, then `s1_reach` /
  `s1_pick` / `s1_walk_to`, `s2_move_joint` / `s2_track_trajectory`,
  `s3_add_posture_task` / `s3_set_task_priority` / `s3_step_wbc`,
  `s4_read_encoder` / `s4_read_velocity` / `s4_apply_torque` / `s4_joint_names`.
- **Oracle verbs** — `create_twin_handle(unit, serial) -> "@twin-<hash>"`,
  `twin_info`, `list_twin_handles`, `release_twin_handle`,
  `clear_twin_registry`, then `oracle_simulate_plan`, `oracle_what_if`,
  `oracle_identify_payload` (C-131). Every answer carries the twin's
  attestation handle and per-constraint margins with their band; an
  identification also carries its transport (`loopback-simulated` vs a real
  replay), so a simulated answer cannot read as a measurement.
- **Flight** — `flight_x500_response(position_m, yaw_deg, duration_s,
  wind_mps, force_n)`: the nominal X500 flown from a hover to a setpoint;
  settling time, overshoot, errors and saturation.
  `flight_x500_hover_power(soc, soc_end, field_elevation_m)`: hover speed,
  duty, current, power and endurance on the electric propulsion model.
  `flight_x500_mission(waypoints_m, wind_mps, wind_from_deg, soc,
  gnss_dropout_s, geofence_radius_m, seed, duration_s)`: a whole mission on
  simulated sensors, returning the flight manager's record.
  `flight_x500_calibration(thrust_constant, torque_constant, motor_inertia,
  drag_coefficient, inertia, pack_resistance, seed)`: plants those factors,
  flies the identification flight, and returns fitted against planted, with
  intervals and a held-out flight's errors. Simulation only.
- `ping` — health check.

## Pitfalls & idioms (from consumer sessions)

- **`sysid.recipes.identifiability_from_jacobian` is generic.** It's a plain
  SVD + condition-number / rank check on any `(n_obs, n_params)` sensitivity
  matrix (returns an `IdentifiabilityReport`) — not bound to jaxterity classes.
  Build the Jacobian with `jax.jacfwd` of *any* forward model and pass it in to
  answer "is my excitation rich enough?" without re-implementing the algebra.
- **A closed-loop fit carries its own identifiability.**
  `identify_closed_loop(robot, capture).identifiability` is that report on the
  regression's design over the samples the fit saw (`<joint>.K_t`,
  `.load_offset`, `.damping`, `.friction`); read it rather than rebuilding the
  design. A window that cannot tell them apart (a joint that never moves)
  still returns a fit, with `identifiability.null_space` naming the
  combination and a warning in `fit.warnings`.
- **Mesh-free zoo models render blank.** The vendored dynamics models (G1,
  SO-101) are inertials-only (`ngeom≈0`), so `mujoco.Renderer` on
  `robot.to_mjcf()` yields empty frames. Replay the simulated `qpos(t)` through
  the full-mesh scene (`examples/assets/<robot>_mjcf/`) with
  `jaxterity.examples._robot_render.TrajectoryRenderer` (FK only). Check `ngeom`
  first.
- **Prefer `zoo.calibrated("so100")`** (real closed-loop calibration) over the
  uncalibrated `zoo.load`. There is no LeKiwi mobile-base model — for
  mobile-manipulation, author the planar kiwi-drive base as a jaxonomy
  `LeafSystem` and compose it with the MJX arm.
- **`Twin.rollout` integrates with a fixed-step RK4.** A free-swinging arm
  diverges at `dt = 0.02` *even under zero torque* (gravity alone); use
  `dt <= 0.01` and raise `n_steps` for the horizon you want. The oracle raises
  on a diverged rollout rather than returning margins computed from `nan`, but
  a bare `rollout` will hand you the `nan`s.
- **Pass `dynamics=` on any hot loop.** `Twin.state_derivative()` builds an MJX
  model per call when you don't; build it once
  (`f = twin.robot.functional_dynamics()`) and `jax.jit` the step, or use
  `Twin.compiled_rollout(dt)`. This is the difference between microseconds and
  a large fraction of a second per step.
- **A free arm's start pose decides its tip-over margin**, not its speed. The
  zoo SO-100's zero pose is extended forward — on a mobile base that is the
  pose that tips it. Declare a tucked pose for anything ZMP-gated
  (`(0, -1.2, -0.8, 0, 0, 0)` clears the LeKiwi floor with room).

## When to escalate to the human

- Frame ambiguity that cannot be resolved from the URDF (e.g., the
  IMU mount orientation is not documented).
- Telemetry that fails schema validation in a way that suggests
  hardware miscalibration, not file format.
- Sysid residuals above the documented threshold (`SysidResult` will
  flag this; the user needs to inspect).
- Attestation handle mismatch between calibration and deployment —
  this is always a human decision; never silently regenerate.
- Anything involving safety-critical deployment (robotic surgery,
  automotive, aerospace). Jaxterity's compliance affordances are
  scaffolding, not certification.

## Where to find more

- `AGENTS/CONTEXT.md` — the contributor-facing architectural orientation.
- `AGENTS/PATTERNS.md` — coding conventions.
- `AGENTS/DECISIONS.md` — ADRs explaining why things are the way they are.
- `docs/quickstart.md` — 10-minute guided tour.
- `examples/nanojaxterity/` — the end-to-end Cartpole demo.
- The zoo entry READMEs — per-robot details, source, license.
