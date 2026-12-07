# Known Gaps

This file documents what Jaxterity does **not** yet do, or does only
partially. It is intentionally public. We would rather tell you what is
missing than have you discover it mid-deployment.

This document is the inverse of [`CLAIMS.md`](CLAIMS.md): that file maps
what we claim works to its evidence; this file lists what we do not yet
claim. The two are kept **symmetric** — when a capability lands, text
moves from here into `CLAIMS.md`; it should never silently appear or
vanish from only one side.

> **Doc-drift rule.** `CLAIMS.md`, `KNOWN_GAPS.md`, and the `README.md`
> maturity pointer form a three-document contract. Closing a gap here that
> is user-visible should add a row to `CLAIMS.md` and update the README;
> the mechanical half of this rule (files exist, cross-references intact,
> gap-anchor phrases preserved) is enforced by
> `test/test_top_level_docs.py`.

If you hit something not listed here, please open an issue —
undocumented gaps are bugs in this file.

---

## Format

Each entry has the same shape:

- **Area**: the part of the system affected
- **Status**: `not yet implemented` / `partial` / `experimental` /
  `known limitation`
- **What works**: the part that does work today, if any
- **What doesn't**: the specific limitation
- **Workaround**: what to do in the meantime, if anything

---

## Currently known gaps

### Calibrated actuator / sensor libraries

- **Area**: the device libraries under `jaxterity/actuators/` and
  `jaxterity/sensors/`
- **Status**: partial
- **What works**: the device abstraction, the current device set, and
  their `validate()` surface exist and import.
- **What doesn't**: the library is **not yet complete** — coverage of
  real actuator/sensor families is still being filled in, and some
  `validate()` checks are shallower than their final form. Specifically,
  every block added in the cross-embodiment coverage round is **sim-tier**:
  the transmission family (`PositionalBacklash`, `Gearbox`, `BeltDrive`,
  `LeadScrew`), the actuation families (`QuasiDirectDrive`, `Stepper`,
  `PneumaticCylinder`), the measurement channels (`CurrentSense`,
  `TemperatureSensor`, `BusChannel`) and the two acausal networks
  (`jaxterity.physics.power_tree`, `.thermal_network`) each ship a model, a
  documented capture protocol, a fitter, and a `validate()` — but every fit
  has only ever been run against synthetic or self-generated traces. No
  hardware capture exists for any of them, and several protocols call for
  instrumentation the bench does not have (a joint-side encoder, a winding
  thermocouple, a phase-current probe, an inline load cell). Treat a fitted
  number from these as *the model working*, not as a measured property of a
  robot.
- **Workaround**: model the device explicitly as a Jaxonomy `LeafSystem`
  if the family you need is not yet covered; for the sim-tier blocks above,
  read each module's `sysid_protocol` before believing a fit — they state
  exactly which instrument the number depends on.

### Multirotor rotor layer

- **Area**: `jaxterity/actuators/rotor.py`
- **Status**: partial
- **What works**: the square-law wrench of any set of rotors, its allocation
  for parallel rotors with saturation reported, a first-order speed lag, and a
  drag at each hub linear in the air velocity across the disc.
- **What doesn't**: thrust does not depend on inflow (climb or forward speed),
  and there is no ground effect, blade flapping or rolling moment of a disc in
  side flow, no dependence of the top speed on battery voltage, and no
  gyroscopic or spin-up torque of the turning mass. No recipe fits the drag
  coefficient. `allocate` clips each rotor on its own, with no priority
  between axes (no airmode); for more than four rotors it takes the
  minimum-norm solution and does not search for another inside the bounds.
  `RotorDrive.validate` has only been run on generated traces.
- **Workaround**: limit the yaw demand before allocating when roll and pitch
  must not give way; model other effects as forces beside the rotor wrench.

### X500-class quadrotor

- **Area**: `jaxterity/zoo/x500/`
- **Status**: partial
- **What works**: a floating rigid body driven by four rotor speeds, with rotor
  drag in a given wind, for use in simulation.
- **What it is not**: a model of a particular vehicle. Its mass, inertia, arm,
  rotor coefficients, time constants and drag are the nominal values of PX4's
  Gazebo model; none was measured, none fitted to a flight, and no simulated
  trajectory was compared with a flown one. The Holybro kit sheet gives a
  wheelbase (500 mm against the model's 492 mm) and no weight, inertia or
  thrust to check the rest against. It is uncalibrated
  (`zoo.calibrated("x500")` raises). There is no body drag, motor idle speed,
  ground contact geometry or sensor placement. Its motor, propeller and pack
  (`propulsion()`, `battery()`) are a maker's motor figures and illustrative
  values, none of them this airframe's parts.
- **The Crazyflie's rotor values** are likewise a source model's, not measured
  here, with no motor lag and no drag along the thrust axis; no controller is
  tuned for it.

### Multirotor flight control

- **Area**: `jaxterity/flight/`
- **Status**: partial
- **What works**: the position, velocity, attitude, rate and allocation cascade
  on a quadrotor in simulation, to a position and heading.
- **What it is not**: flown or checked against a vehicle, or PX4's controller.
  `quadrotor_diagram` reads the true state, holds a constant setpoint and has no
  ground; sensors, an estimator and a mission come with `quadrotor_system`.
  There is no trajectory generator or velocity and acceleration feed-forward.
  Its default gains are
  tuned on the nominal X500, not taken from PX4 and not tuned on hardware. The
  allocator gives up yaw first but has no airmode and feeds no saturation back
  to the integrators. After a vertical step the last 1 % closes slowly, on the
  velocity integrator; a sudden 3 m/s wind at hover moves the altitude by about
  5 mm. Gains, rates and bounds are not checked for stability.
- **Workaround**: for another airframe, build an `Airframe` and retune; for
  estimated rather than true state, use `quadrotor_system(sensors=...)`.

### Electric propulsion

- **Area**: `jaxterity/flight/propulsion.py`, `physics/propulsion_network.py`
- **Status**: partial
- **What works**: motors and propellers on one battery in the flight loop, as an
  averaged model checked against Jaxonomy's compiled units.
- **What it is not**: compared with a bench or a flight. The averaged block
  drops the motor inductance. Thrust and torque are static (no inflow or
  advance ratio), there is no iron loss, no-load current, heating or
  temperature dependence, and the pack's resistance does not change with
  charge. There is no low-voltage cut-off: the pack delivers down to zero
  charge whatever its voltage under load. Its end there is a linear fall over
  the last 0.1 % of charge, chosen so that a run and its gradient pass through
  it; it is not a cell's measured collapse, and no BMS or speed controller was
  compared. With `network=True` the end is all or nothing at zero charge, and
  the units' motors are left braking, not open. `hover_point` takes no account
  of the end: asked at zero charge it still gives a hover. The `network=True`
  flight is compared with the averaged block in position and shaft speed only,
  not in pack voltage or current. The speed controller is a feed-forward map
  and a proportional gain on the true shaft speed, not any product's firmware.
  The allocator still bounds speed commands by the
  airframe's top speed, not by what the sagging pack can reach. The
  controllers' thrust map is at sea-level density, so a hover started at a 3000
  m field sags about 0.75 m before the velocity integrator takes it up. One
  battery cannot be shared by calling Jaxonomy's unit builder several times (it
  fails to compile), so the compiled reference joins four units to the pack
  outside the circuit, through a half-millisecond lag.
- **Workaround**: none needed for flight-loop studies at the stated fidelity.

### Air and wind

- **Area**: `jaxterity/flight/environment.py`
- **Status**: partial
- **What works**: density from altitude (standard atmosphere), shear,
  Dryden turbulence and a discrete gust at the vehicle.
- **What it is not**: a wind load on the airframe beyond rotor drag — there is
  no body drag, no side force or moment from the airframe, and thrust does not
  depend on inflow. The turbulence's scale lengths, intensities and airspeed are
  taken at a nominal height and the steady wind speed there; they do not follow
  the vehicle, and a context takes them from a new speed only through
  `set_wind` (see "Many flights from one build"). Every rotor sees the same air. No terrain, thermals or
  measured wind. The discrete gust has no randomness: its shape and start are
  as built, whatever the key.
- **Workaround**: build a gust of the shape wanted.

### Navigation estimator

- **Area**: `jaxterity/flight/navigation.py`
- **Status**: partial
- **What works**: the controllers fly on an extended Kalman filter of
  position, velocity, attitude, gyro and accelerometer bias and barometer bias,
  from seeded sensor readings, through GNSS dropouts.
- **What it is not**: any autopilot's estimator, or checked against one or a
  flight. GNSS latency is not compensated and there is no GNSS position bias
  state; magnetometer bias or a wrong field goes straight into the heading;
  there is no IMU misalignment, scale error, lever arm or vibration; no
  innovation gating or fault detection; the quaternion is filtered additively
  and renormalised; the filter starts from the true initial position, velocity
  and attitude, as a vehicle aligned at rest. The sensor errors are
  illustrative values, not any part's.
- **Workaround**: set `SensorSettings` from the parts' data sheets and check
  the filter's three-sigma band on your own flights.

### Flight manager and ground

- **Area**: `jaxterity/flight/mission.py`
- **Status**: partial
- **What works**: arming, take-off, waypoints, return, landing and the battery,
  GNSS, geofence and command-link failsafes, and flight termination, as a state
  machine at 50 Hz, with a record.
- **What it is not**: an autopilot or a safety case, and checked against no
  rule. No operator, terrain or obstacles, rally point, motor or sensor fault,
  parachute, pre-landing site check or re-arming.
- **Command link**: a flag, with no radio behind it (range, latency, traffic).
  It follows PX4's data-link-loss parameters, without PX4's delay in hold
  before acting (`COM_FAIL_ACT_T`), disarm action, per-mode exceptions or an
  operator taking over, so a link hold goes on until the battery or GNSS
  conditions end it. A link return or hold due while holding for a GNSS fix
  waits for the fix, where PX4 would land.
- **Termination**: a command to stop the rotors, read at the manager's samples
  (up to 20 ms late; a shorter pulse can be missed). The motor model then
  brakes the propellers, as on disarm. The MCP tool offers neither it nor the
  link. How far a terminated vehicle goes is tested only in still air on the
  true state, with the ground's spring and damper for an impact: it says
  nothing about damage. The battery
  monitor reads the true charge, and the reserve is a fixed fraction, not an
  estimate of the energy to get home: on a mission longer than the pack the
  vehicle turns back, comes down where the pack empties and stays in return.
  With GNSS lost the horizontal position is
  dead reckoning, so a landing then drifts (about 10 m in the default flight,
  8 s without a fix and then 17 s of descent). The setpoint moves toward each target
  with no speed feed-forward, so the vehicle trails it by about 3 m at cruise.
  The geofence is judged after the fact: the vehicle passes it by a metre or
  two; and only while flying the waypoints, so take-off, hold and return do not
  act on it. The manager takes at most one change per 20 ms, and the record is
  written one sample later, so a change in a run's last 20 ms is not on it. The
  filter is not told that the vehicle is on the ground, so without fixes its
  position goes on drifting after touchdown. On disarm the averaged motor model
  brakes the propellers and returns current to the pack. The ground is a spring and damper under the centre of mass with a
  levelling torque, only at world `z = 0`, where a mission must start: no landing gear, contact points,
  friction cone or tipping. The accelerometer's truth divides by its own mass
  parameter, which `set_flying_mass` changes with the body's. A context cannot
  be built inside a traced function (Jaxonomy's filter keeps what it saw), so
  build contexts first and set parameters inside.
- **Gradients**: they are derivatives with the instants of every change and
  every active bound held. Through a flight with a mode change, forward mode
  equalled the central difference only at a step too small to move anything;
  with a step that moved the change by one 20 ms sample the difference was
  three times the derivative. Do not tune across mode changes by gradient.
- **Workaround**: tune on a segment without a change, and judge missions by
  sampling.

### Many flights from one build

- **Area**: `jaxterity/flight/system.py` (`QuadrotorSystem.with_conditions`,
  `set_flying_mass`), `environment.py` (`set_wind`, `seed_turbulence`),
  `navigation.py` (`seed_sensors`), `propulsion.py` (`set_soc`)
- **Status**: partial
- **What works**: the wind's speed and direction, a payload's mass and the
  start charge are values of a context, traceable, so one built system flies
  under `vmap` over any of them and has forward- and reverse-mode gradients
  with respect to them on a flight without a mode change. So are the
  turbulence's and the sensors' random streams, from a key each
  (`gust_key`, `sensor_key`), with no gradient: a member is reproduced from
  its key alone.
- **What it is not**: a context's other values. What the build fixes stays: the
  turbulence's nominal height and sample time, the shear law, and the Dryden
  lengths, which follow the height alone; how a stream comes from its key (the
  key folded with each block's name; the sensors take the default threefry
  keys only), so one key sets all the sensors together and a single sensor's
  stream is set only by hand, through its `noise_key` parameter; the sensors'
  noise levels and biases, which the filter was tuned to; the discrete gust's
  shape, which has no randomness; and every check made at
  build, so a payload the rotors cannot lift, or a charge that cannot hover the
  airframe, is flown and not refused. The payload is a point mass at the centre
  of mass: it adds mass and no inertia, offset or swing. The controllers, the
  estimator and the manager are designed for the bare airframe and stay so, so
  a heavy payload shows their mismatch. The ground's spring is sized to the
  flying mass, which keeps its sink. A flight built armed, with no mission,
  starts its shafts and speed controller at a hover at the charge it was built
  for, so another charge on its context differs from the flight built for it by
  the settling of that. The compiled propulsion network (`network=True`) fixes
  its charge when it is compiled, and a constant wind vector has no speed or
  direction to set. A wind set on a context is not guaranteed to match the
  flight built for it bit for bit, since the turbulence's parameters are
  derived again in traced arithmetic (they agree to 1e-9 in the tests); a
  payload and a charge are. A gradient across a mode change is as unsound as
  ever (see "Flight manager and ground").
- **Workaround**: build another system for what a context cannot hold.

### Multirotor calibration

- **Area**: `jaxterity/sysid/_multirotor.py`, `calibrate/multirotor.py`, `calibrate/px4.py`
- **Status**: partial
- **What works**: an equation-error fit of a quadrotor's model from one flight,
  its intervals, and a held-out prediction, on planted values in simulation.
- **What it is not**: a calibration of any real vehicle. No flight or bench data
  has been used, and the simulation that makes the data shares the equations
  the recipe fits. It takes as known the weighed mass, the hubs' places about
  the centre of mass, principal axes along the body axes, the motor constant,
  the pack's open-circuit curve and polarisation time constant, the speed
  controllers' rpm scale (a wrong pole count is absorbed into the fitted values
  without a word) and calm air. A constant turning acceleration about each
  axis is fitted beside the parameters, which takes up a centre of mass off by
  millimetres or a steady wind; what varies with the manoeuvres is not.
  The airframe model has no reaction torque from rotor acceleration, no rotor
  gyroscopic torque, no inflow effect on thrust or torque and no drag beyond the
  rotors': on a real log the fitted values, the yaw inertia first, would absorb
  them, and the stated intervals (with their 0.5 % model-error allowance) would
  not. A parameter whose whole-flight standard deviation exceeds 20 % is not
  fitted. The identification flight leaves little duty headroom: it needs a
  charged pack near sea level. The values are stated at a 250 Hz record; below
  100 Hz the intervals can miss the truth, and the recipe says so.
- **Records that are not clean flight**: samples where a rotor idles or the
  thrust does not carry the weight, and windows across gaps in the time stamps,
  are left out with a warning. A vehicle light on its feet, thrust near its
  weight, passes for a flying one: crop the record. A residual above 0.5 m/s^2,
  0.05 rad/s, 10 rad/s or 0.1 V is warned of; below those, a wrong signal can
  still bias the fit.
- **PX4 logs**: never run on a log from a flight, nor with `pyulog` installed.
  PX4 does not say which current `esc_current` is; where it is the current drawn
  from the pack (not the winding current), the torque constant, motor inertia
  and yaw inertia cannot be fitted. `sensor_combined` must be logged at 200 Hz
  or more and `esc_status` at 50 Hz or more (100 Hz for winding currents).
  PX4's default log has `esc_status` at 10 Hz, so it is refused: the logger's
  high-rate profile (`SDLOG_PROFILE`) records it faster. The speed controllers'
  own report rate and whether their currents are averages or instants are not
  known. That profile still has the battery at 5 Hz: in simulation, 5 Hz
  readings that are instants rather than averages put the pack resistance off by
  up to 2.8 %. The accelerometer and gyro are used as logged, without PX4's bias
  estimates.
- **Workaround**: record winding currents, or measure the propeller's torque and
  the motor's step response on a thrust stand.

### GNSS receiver and barometric altimeter

- **Area**: `jaxterity/sensors/gnss.py`, `barometer.py`
- **Status**: partial
- **What works**: sampled readings with seeded white noise and a random-walk
  bias; GNSS latency and dropout windows.
- **What it is not**: a model of any receiver or part. Every noise value
  defaults to zero and none is shipped. GNSS reports local metres, with no
  geodetic coordinates, antenna offset, satellite geometry, correlated
  (Gauss-Markov) error or velocity bias, and its latency is a whole number of
  sample periods. The barometer reads altitude, with no atmosphere, pressure,
  temperature or airflow effect. `validate` checks the white noise of a still
  trace only; bias, walk and latency have no fitter. A block sampling an output
  at the same instant reads the previous sample. No MCP tool of their own.
- **Workaround**: set the parameter `noise_key` to change the seed in a context;
  feed a pressure model and your own sensor block if pressure is what the
  consumer reads.

### System-identification recipes

- **Area**: `jaxterity/sysid/` recipe layer
- **Status**: partial
- **What works**: forward-mode system identification is real and
  exercised end-to-end — see `examples/sysid_so101.py`, which differentiates
  *through* MJX's joint-limit constraint solver to recover joint damping.
  (Reverse-mode through the same solver is now also available via
  `implicit_vjp=True` — one backward pass for all parameters; see
  `jaxterity.robot.implicit`.) The active path is guarded: a design-time
  identifiability report (`excitation_identifiability`) scores a probe's
  Fisher information before any fit, physically non-negative parameters are
  bound-projected during the LM, and under-informed fits return named
  warnings instead of silent nonsense. An identification's observer (the
  active fit's and its limit check's, the payload fit's, the probe design's,
  the robot recipes') integrates once across the excitation and reports the
  state at each sample time, so its compiled program is one size whatever the
  number of samples.
  The per-device LM recipes (`sysid.actuator` for Servo / BLDC /
  SeriesElastic) recover their identifiable parameters both on self-generated
  round-trips and on **independent-integrator** traces — telemetry produced by
  a different integrator (SciPy `Radau`) than the fitter's own RK4, frozen
  under `test/sysid/data/independent/` and checked in
  `test/sysid/test_actuator_recipe_independent.py`. That rules out a
  discretization/sign bug shared between the fitter and its own data generator.
  There are additionally **cross-model** oracles built from jaxonomy (the
  upstream engine), not from a transcription of the device ODE at all: the SEA
  from acausal Inertia/Spring/Damper primitives, and the BLDC from an acausal
  `IdealMotor` (its own R/L/back-EMF/torque equations, with the current-loop P
  folded into an effective resistance so no feedback crosses the acausal
  boundary). A sign or coupling error in jaxterity's own SEA/BLDC equations is
  caught even if copied identically into the integrator transcription. The
  Servo additionally has an independent-*implementation* oracle (a jaxonomy
  causal block diagram on the BDF solver) — a distinct engine, though not
  independent physics, since its nonlinear feedback can't be a passive network.
  Beyond the stack entirely, the **DC-motor recipe** is validated against real
  hardware: on the EMPS positioning-rig benchmark it recovers the rig's
  mass+friction to within 0.2% of the paper's own identification and predicts a
  held-out trace (opt-in `external_data` test under `test/sysid/external/`;
  data fetched on demand, not vendored — see its README).
- **What doesn't**:
  - The higher-level **sysid recipe catalogue** (turnkey per-regime recipes)
    is **not yet complete**; some recipe paths (e.g. the contact recipe) are
    still being hardened.
  - **External-to-stack validation covers only the DC-motor recipe.** The
    in-stack cross-model oracles (jaxonomy) could miss a physics error shared
    across the stack; the EMPS check closes that for the **DC-motor** recipe
    against real hardware, but the **BLDC / SEA / Servo** LM recipes have no
    equivalent open real dataset (no clean public trace with commanded current +
    high-rate current, input torque + both-side positions, or a real position
    setpoint loop). External validation for those still needs our own bench
    capture. (The EMPS test is also opt-in, not a standing CI gate.)
  - **Transmission backlash is fit only in simulation.** The model and the
    fitter now exist: `PositionalBacklash` (true angular play through a
    compliant mesh) with a dual-encoder fitter and the model-free `lost_motion`
    cross-check, against the new `BacklashTelemetry` schema. What is still
    missing is (a) recipe integration — `sysid.actuator` for `HarmonicDrive`
    still holds `backlash_v` at its prior, and the module docstring's
    "1-parameter LM fit on the velocity-rolloff residual" is not implemented
    (`jaxterity/sysid/_actuator.py`) — and (b) any *real* dual-encoder capture:
    no robot on the bench has a joint-side encoder, so the fitter has only ever
    seen synthetic traces.
  - **BLDC electrical split (R / L / Ke) is weakly identified.** Under the
    free-shaft current-chirp protocol the stiff current loop pins only the
    `Kt/J` ratio (plus `b`, `Fc`); the recipe returns R/L/Ke but flags them as
    weakly constrained, and they have only ever been exercised on synthetic
    telemetry. Separating them needs a locked-rotor current-step protocol with
    phase-current sensing (≥1 kHz) — not present on the LeKiwi rig, whose
    captures expose a PWM-duty proxy, not current.
  - **A sample time off the fixed step's grid ends a step there.** The
    observers' fixed-step RK4 (5 ms) lands on each sample and continues from it,
    so a sample between two steps shortens one; the states then differ from an
    integration from 0 to each sample by the step's truncation error (up to
    9.2e-7 rad and 1.1e-4 rad/s on the SO-101 at 24 samples 8.3 ms apart), and a
    fit from the same telemetry moves by at most 5.1e-8 (the active fit's
    damping at seven samples, 5e-4 of its 95 % interval's half-width; the
    inertial recipe's mass on 20 samples by 8.8e-9). Samples on the step's grid
    (the active fit's default 0.1 and 0.2 s) give the same states to rounding.
- **Workaround**: drive the forward-mode sysid primitives directly, as the
  SO-101 example does; trust `Kt/J`, `b`, `Fc` from the BLDC recipe and treat
  the electrical split as a prior until locked-rotor data exists.

### Object-side identification (grasped payloads)

- **Area**: `jaxterity/objects/`
- **Status**: partial (sim-tier)
- **What works**: a held object's mass/CoM (optionally principal inertia)
  identified from the robot's own joint telemetry — `attach_payload` welds a
  `RigidPayload` into the lowered model as a real MJX body, and
  `identify_payload` reuses the active lane's projected forward-mode LM with
  the full T-219 guard set (`payload_identifiability` before the fit,
  non-negative bound projection during it, named unresolved warnings after
  it). Loopback-planted recovery is exact on so100 (mass + 3-axis CoM) and
  cartpole, seeded-bit-identical; `Twin.with_payload` re-attests per object
  (C-120).
- **What doesn't**:
  - **No real-hardware payload capture yet.** Recovery is proven against the
    seeded loopback (the C-103 pattern), not against a real arm holding a
    real object. The hardware path is the same C-109 telemetry channel via
    `ReplayLink`, but until a bench capture exists this is a **sim-tier**
    claim — do not present it as hardware-validated.
  - **The grasp is a rigid weld.** Gripper/grasp compliance is not modeled;
    a soft grasp contaminates the fit (the payload appears lighter/springier
    than it is). A compliant-grasp variant needs the contact recipe.
    The weld is now *measured*, not just assumed: the demo notebook holds
    the same probe through a stock-MuJoCo contact simulation of the grasp
    (six friction pads, servo squeeze, free ball) — mm-scale ball settle and sub-degree coast
    deviation on the main arm joints (~3° on wrist_roll) vs the welded
    model (C-124). That bounds
    the idealization in simulation; a real gripper's compliance remains
    unmeasured.
  - **`inertia_diag` needs a much richer probe** than the default coast kick
    (quasi-static probes carry no inertia information — the report says so,
    by design). Principal *axes* are not fitted at all (the prior's
    orientation is kept; refitting them is a structural rebuild).
  - **CoM observability depends on the articulation.** A low-DOF robot
    (e.g. the planar cartpole) cannot see out-of-plane CoM components; fit
    subsets (`fit=("mass",)`) are the honest scope there.
  - **Contact/impact fits are the smooth/event path, not MJX contact.**
    `identify_restitution` differentiates through impacts via the saltation
    lane on the analytic 1-D bounce (vertical drop, known gravity, no drag,
    no spin); `identify_squeeze` fits a 1-D lumped law (`F = k·x + c·x·ẋ`),
    not a mesh/FEM contact model. Gradients through **MJX's contact
    complementarity solver** remain out of scope (contact-capable models
    are still rejected by the implicit reverse-mode wrap — see
    §System-identification recipes). Extracting impact times / squeeze
    traces from real sensors (audio, camera, gripper current) is the
    caller's problem today — no extraction pipeline ships.
  - **A semantic prior is a declared guess, not evidence.**
    `SemanticPrior` (C-132) seeds and bounds the fit, which is exactly why a
    wrong bracket can pin the answer to its own edge; the result names the
    pinned parameter and the recipe records that a guess was involved, but
    nothing here validates the guess. The material densities are wide
    order-of-magnitude brackets, not a materials reference, and no model is
    called from the library — whoever produced the guess names themselves in
    `source`.
  - **Enrollment vets the prior's heaviest mass, not its whole box.**
    `vet_probe` sweeps probe *speed* at the upper mass bound with the declared
    CoM; the CoM box corners are not swept, and grip slip is not modeled.
    Measured while building it: from a tucked pose, speed moves the tip-over
    margin under 1 mm across 0.1–0.3 rad/s while the pose moves it tens of mm
    — so the speed derate is a fine adjustment and a refusal means "re-pose",
    which the message says. The whole enrollment arc is **sim-tier** (seeded
    loopback heft, representative base profile).
  - **Probe design is a local ascent over coast probes only.**
    `design_probe` gradient-ascends from a starting probe: it finds a better
    probe, not the global optimum, and it only shapes the coast family
    (initial pose + kick) — it cannot design torque *trajectories*,
    multi-phase probes, or contact-making probes. Second-order autodiff
    through the simulation also makes each ascent step expensive on
    high-DOF arms (fine on cartpole-class models; budget minutes on so100).
- **Workaround**: check `payload_identifiability` before probing; fit the
  subset the probe can actually resolve; treat unresolved warnings as "do
  not trust", not noise. For probe design, start the ascent from a few
  different `excitation0` candidates and keep the best
  (`probe_information` ranks them).

### Whole-body control

- **Area**: `jaxterity/wbc/`
- **Status**: partial
- **What works**: the task DSL (`PostureTask` / `EndEffectorTask` / `CoMTask` /
  `MomentumTask` / `ContactTask`, soft-weighted hierarchy) with the JAX-traceable
  QP (`qp_solve`) and kinematic `WBCSolver`; the centroidal primitives
  (`contact_jacobian`, `centroidal_momentum_matrix`, …); the contact scheduler
  (`ContactSchedule` / `periodic_gait`) wired into the QP via
  `contact_tasks_from_schedule`; and the **dynamics-consistent** solve
  (`solve_whole_body`) — one QP over `[qdd, contact forces]` with the
  unactuated-row (floating-base) equations of motion as a hard equality,
  unilateral gated force bounds, and realizable-torque recovery
  (`inverse_dynamics` is the fixed-base special case). Exercised on the real G1
  in double support (`test/wbc/test_dynamics.py`: forces carry the robot's
  weight, base rows satisfied, swing foot transmits no force).
- **What doesn't**:
  - **No friction cone.** Tangential contact forces are bounded only by a
    magnitude cap; the pyramid/cone inequality needs general inequality rows
    that `qp_solve` does not yet expose.
  - **Soft hierarchy only.** Task priorities are weights, not a strict
    lexicographic cascade.
  - **No closed-loop walking.** The gait scheduler + WBC solve one tick;
    swing-foot trajectory generation, footstep planning, and a stabilized
    walking loop on the G1 are not yet built (the reduced-order LIP /
    capture-point models in `jaxterity.locomotion.reduced` are the planning
    ingredients).
- **Workaround**: for locomotion research use the vendored learned G1
  joystick policy (`jaxterity.locomotion`); for manipulator torque control the
  fixed-base path (`WBCSolver` + `inverse_dynamics`) is complete.

### Learned policies and the MJX path

- **Area**: `jaxterity/policies/`
- **Status**: known limitation
- **What works**: the layered code-as-policies API + the policy evaluation
  harness, and the S2 skills integrate **real MJX** via
  `S4.step_with_acceleration` (inverse dynamics → force → MJX RK4), not the
  `set_state` math facade — so the layered stack steps through the MJX
  dynamics. The eval baselines are non-vacuous.
- **What doesn't**: the deployment under-actuation case is not yet covered —
  the layered stack force-controls every DOF via `qfrc_applied` (the zoo robots
  carry no `<actuator>` limits); a robot with explicitly limited actuators would
  need a WBC dynamics-consistency constraint on the unactuated rows. Floating
  base in the layered stack is not yet supported.
- **Workaround**: for explicitly under-actuated hardware, add the
  consistency-constrained WBC before trusting the layered torques.

### Per-unit twin + predictive self-check

- **Area**: `jaxterity/twin/`, `jaxterity/selfcheck/`, and the active /
  thermal calibration in `jaxterity/calibrate/`
- **Status**: partial
- **What works**: the full software stack, exercised end-to-end in simulation
  (`examples/selfcheck_demo_so101.py`). A per-unit attested `Twin` composes a
  calibrated `Robot` with off-body physics (`ServoThermal`, and `BatterySag`
  for `lekiwi_twin`); active system identification runs over a bus abstraction
  with a seeded loopback fake (`jaxterity calibrate --active --port loopback`);
  the self-check `CoProcessor` rolls the twin forward beside a controller; the
  `SafetyMonitor` returns Ok/Derate/Veto (servo-thermal ceiling, bus-voltage
  floor, torque/joint margins) naming the binding constraint; `preflight`
  verifies a candidate policy against a twin; and a unit's per-servo thermal can
  be **fit from telemetry** (`fit_servo_thermal` / `calibrate_twin_thermal`).
  The full chain also runs on **real LeKiwi** artifacts
  (`examples/selfcheck_demo_lekiwi.py`): closed-loop active self-ID beats the
  frictionless baseline on held-out real data (16–45 % across all 6 arm joints),
  the `so100` zoo calibration is a real fit (`synthetic:false`), the battery sag
  is fit from a real aggregate-load trace, a reduced NumPy co-processor holds
  rate on the real Pi with zero deadline misses, and the twin vetoes a thermal
  overload **and** a brownout that a body-only model proceeds on; pre-flight
  rejects an unsafe trajectory; the run is reproducible from a `run_hash`.
- **What doesn't**:
  - **The MJX-body chain runs on the workstation, not on-device.** Twin
    rollout, vetoes, and pre-flight need JAX/MJX; the Pi runs NumPy only, so the
    on-device pieces are the capture + the reduced co-processor. The on-silicon
    end-to-end run with a recorded video is not yet claimed.
  - The brownout fires on an **aged-battery scenario** (real `R_int` × wear; a
    healthy bench pack won't brown out a realistic floor), and the overlay video
    is a rendered dashboard (+ Rerun `.rrd`), not a 3D Rerun-viewer capture.
  - **Gravity-loaded joints are weakly identified** by this excitation when the
    duty-cycle `load` proxy carries the holding torque (`gravity="proxy"`, the
    default): it represents a large quasi-static gravity torque poorly, so the
    held-out improvement is modest (elbow ~16%) versus a gravity-neutral,
    dynamically-excited joint (shoulder_pan ~45%), and the elbow's Coulomb
    friction has a near-zero gradient (its field log fits it at -0.0015 N·m,
    standard error 0.0024; held, and the fit's warnings say so). Given the
    model's gravity torque at each logged pose instead (`gravity="model"`), the
    elbow's commissioning fit puts Coulomb friction at 0.0117 N·m (95 %
    interval 0.0072 to 0.0162) and its held-out torque error at 0.0442 N·m,
    against 0.0463 with the proxy's. Its held-out *reduction* reads 38 %, but
    against the frictionless model in the same mode, so the two modes'
    reductions do not compare. How much of the holding torque the duty does
    show is not identified by these captures: a free share of the model's
    gravity, fitted beside the proxy, comes out 0.65 on the commissioning
    capture and 0.49 on the field log (standard errors 0.03 and 0.04). So `"model"` takes it whole, and the default stays `"proxy"`.
  - The real serial bus is driven **read-only + commanded position-mode capture**
    on-device (validated); `SerialBusLink.run_excitation` (in-process drive) stays
    a stub by design — the Pi lacks the JAX/MJX stack, so the supported route is
    split capture → workstation fit.
  - There is **no LeKiwi mobile-base URDF** in the zoo: `lekiwi_twin` attaches
    the shared-battery model to the SO-100 *arm* (no wheels/base in the
    dynamics). The `lekiwi_twin` battery builder defaults (`V_oc`/`R_int`) are
    now **fitted** from the real committed aggregate-load trace
    (`scripts/fit_twin_defaults.py`, pinned by
    `test/twin/test_default_provenance.py`) — subject to the duty-vs-torque
    current-frame caveat in `calibrate/battery.py`; the per-servo
    torque→current gain `k_i` is *not* identified by that trace and stays
    representative.
  - **Thermal identifiability**: a temperature+torque trace fixes only
    `k_pwr/C_th` and `R_th·C_th`, so `C_th` is held known (from
    geometry/datasheet). `so101_twin`'s thermal defaults remain
    **representative by measurement**: running `fit_servo_thermal` on the real
    committed `temp_C` traces (`scripts/fit_twin_defaults.py`) shows they carry
    no usable thermal signal — the register is 1 °C-quantized and the 14–16 s
    excitations are far shorter than the servo thermal time constant. A
    per-unit thermal fit needs a dedicated several-minute heating capture.
    A **dedicated static-hold capture** now exists
    (`scripts/lekiwi_thermal_capture.py`) and has been run on LK-0001: it
    produces real dissipation (2–3 °C on the two joints the home pose loads,
    versus nothing from the 16 s captures) and still does **not** identify
    `R_th`/`k_pwr` — every servo fits non-physically because the 5-minute hold
    was shorter than the thermal time constant and the 3-minute cooling tail
    decayed by 0.0 °C, so the regression never sees the cooling term. Four of
    six joints read exactly zero duty at that pose. Next capture: 20–30 min
    hold, longer tail, per-joint loaded poses. The trace and the verdict are
    committed (`test/calibrate/data/lekiwi/thermal_hold.json`).
    The 1 °C wall is now *modeled* rather than merely reported
    (`jaxterity.sensors.TemperatureSensor`, and `quantization_floor` returns
    the standard-error floor a given capture cannot beat), and
    `jaxterity.physics.thermal_network` shows what a second sensor would buy:
    with the winding *and* the housing instrumented, all four two-node
    parameters are identifiable. Neither closes the gap on hardware — no servo
    on the bench reports a winding temperature, and the long capture is still
    unrun.
  - The co-processor runs the twin in **Python/JAX** (no Jaxility lowering): it
    holds tens of Hz on a dev host; low-hundreds-Hz needs a shorter horizon or a
    lowered co-processor (future work). The monitor's joint-limit check is
    opt-in (meaningful only on a control-fine-horizon prediction).
  - The safety envelope is **operator-declared** — nothing derives a unit's
    limits for you.
  - The reflex (`ReflexController` / `SimplexSwitch`, C-128) closes the
    recovery-controller gap in software, with three limits of its own:
    **no measured WCET** (the arithmetic is fixed-cost and branch-free by
    construction, but no bound has been measured — that needs the lowered
    build, Jaxility T-130); the thermal and bus rows are **quadratic in
    torque**, so each tick relinearizes them a fixed number of times and the
    decision reports any residual violation rather than hiding it; and when a
    mechanical row and the thermal budget genuinely conflict (stopping before
    a joint limit can need more torque than the servo can sustain), the
    resolution is a **declared priority**, not a proof — the stop wins, the
    budget is spent, and the decision names the row that yielded. "Certified
    reflex" is the organ's name in the architecture; it is not a
    certification claim.
  - The oracle (`jaxterity.oracle`, C-129) samples the posterior over the
    twin's **off-body** fitted leaves only (thermal, actuation scale,
    battery). Body and payload parameter uncertainty is **not** propagated as
    a sampled axis — a payload's own interval is reported by the
    identification verb and enters the enrollment lane as a worst case
    instead. Bands are empirical quantiles over a handful of draws, not
    theoretical confidence intervals, and draws are clipped to stay physical,
    so a posterior wide enough to cross zero shows a piled-up lower tail.
    The tip-over screen reads a joint trajectory in DOF order, so it does not
    yet cover floating-base or ball-joint models.
- **Workaround**: use the simulated self-check + loopback paths today; the hardware
  run and the lowered co-processor are tracked, not stubbed.

### Per-unit health checkup (`jaxterity checkup`)

- **Area**: `jaxterity/checkup/` and the `jaxterity checkup` CLI
- **Status**: partial
- **What works**: one command composes a directory of on-device
  commanded-excitation captures into a gated per-unit report card: per-joint
  closed-loop friction fits with 95% CIs, the battery Thévenin fit and a
  brownout-margin gate, coarse actuation-health checks (response ratio vs the
  commanded excitation), a versioned triage score, a serial-keyed run store
  with per-parameter drift series, and a self-contained HTML report
  (`--html`). Deterministic given fixed timestamps; exercised end-to-end on
  the committed real LeKiwi captures in CI.
- **What works (added with T-229)**: capture motions are **tip-over-gated
  before they run** on a mobile base: `jaxterity checkup --plan-out` emits a
  stability-vetted plan (start pose, bounded transit speed, per-joint
  excitation centers *at the pose* with amplitudes derated to clear a
  quasi-dynamic ZMP margin floor, plus the load trace), and the on-device
  scripts consume it (`--plan`), refusing entries the plan marks infeasible.
  The recorded poses of the real 2026-07-28 tip-over session are the
  committed regression fixture.
- **What works (a unit's whole life)**: each plan entry carries its predicted
  95 % interval widths at a stated noise level; `run_checkup` takes the user's
  pass line (`requirement=`) and scores separately captured trajectories
  (`validation=`) on the card; a report builds the unit's twin (`twin()`) and
  names the unit (`unit_handle`, over serial, robot and battery fit); a
  recalibration keeps the previous value of what it could not identify
  (`apply_to(previous=)`), `compare_fits` reviews two fits on one held-out
  window, and `zoo.recalibrate` keeps the fit it replaces under its handle;
  `twin.twin_staleness` says which parameters moved since a verdict;
  `CheckupStore.alerts` flags drift past a threshold with the method and pose
  changes for that pair. Walked through in `SKILL.md` and
  `examples/unit_life_so101.py`.
- **What works (intervals inside the physical bound)**: a quoted interval never
  reaches below zero; one that did is clipped there and the card says it was
  clipped, with the interval before clipping (`JointCheckup.clipped`,
  `interval_note`).
- **What works (a fit judged by its replay)**: a log replays open loop through
  a unit's model (`calibrate.replay_commanded_capture`) and is judged per
  signal against a band (`calibrate.replay_parity`);
  `calibrate.identify_simulation_error` fits damping and friction to that
  replay, with the measurement calibration the replay uses held, and reports
  its held-out torque error beside its replay error. With `gravity="model"`
  the checkup, the fits and the replay take a joint's holding torque from the
  robot's gravity at each logged pose (`JointCheckup.gravity` records it, and a
  drift series that changes it says so).
- **What doesn't**:
  - **A clipped interval is the Wald interval cut at zero**, not an interval
    from a fit on a transformed parameter: it keeps the Wald interval's
    coverage and says that the data cannot exclude zero friction, but its lower
    end is the bound, not an estimate.
  - **Predicted interval widths do not predict bias.** Where the torque noise
    is large against a joint's torque signal (the yaw joint in a tucked pose, a
    light wrist), the noise in the logged load biases the closed-loop fit toward
    zero friction and its spread falls below the predicted width. The default
    noise levels are one unit's measured fit residuals.
  - **On the one field log there is, no fit lowers both errors.** The
    SO-101's `validation_shoulder_pan` capture, replayed through the twin of
    its commissioning checkup: the torque fit lowers the held-out torque error
    (0.176 to 0.150 N·m) and leaves the position band (0.103 rad against
    0.066, at 0.88 s); the replay fit never leaves either band (position 0.026
    rad, velocity 0.20 rad/s) at a held-out torque error of 0.180 N·m, between
    the current fit's and the frictionless model's (0.192). Which error accepts
    a fit is the user's call; each fit reports both. A torque fit constrained
    to the band is not offered.
  - **The elbow's field log replays inside its band only with the model's
    gravity.** With the duty proxy carrying the holding torque, the elbow's
    log (`validation_elbow_flex`, the twin of its checkup on
    `commanded_elbow_flex`) is replayed inside its position band by no fit:
    the current fit, the torque fit and the replay fit all leave it at 0.26 s
    (0.187, 0.187 and 0.185 rad against 0.067), and the replay fit leaves
    Coulomb friction at zero. The log holds the arm at a pose that needs
    0.225 N·m against gravity on average, and the proxy's scale and offset
    fitted at the commissioning pose give it 0.178. With `gravity="model"` all three stay
    inside both bands and never leave them (position 0.0276, 0.0355 and
    0.0276 rad), and the replay fit's Coulomb friction comes off zero
    (0.0207 N·m, identified, no bound hit). What that costs: on the log's
    held-out tail, where the torque score refits the proxy's scale and offset,
    those fits predict the servo's torque worse than the proxy-carried ones
    (0.062 to 0.065 against 0.055 to 0.056 N·m), as a duty that shows part of
    the gravity torque would make them. Two logs of two joints of one unit:
    nothing here generalises them, and the other gravity-loaded joints
    (shoulder_lift, wrist_flex) have no field log.
  - **The replay holds the other joints locked**, as servos in position mode
    hold them: a unit whose other joints yield under the moving joint's
    reaction is not modelled. The replay is sensitive to that choice: letting
    the held joints move within each step lowers the SO-101 shoulder_pan's
    inertia 2.5 % at its field log's pose and raises the current fit's
    position error there from 0.041 to 0.066 rad.
  - **A fit with a Gaussian prior has been checked on simulated units only**
    (`identify_closed_loop(..., prior=)`): no prior from real units' fits has
    been tried, so nothing says one describes real units.
  - **Drift alerts compare each run with the first**, against a relative
    threshold; there is no trend test, and pose attribution covers damping only.
  - **The unit's twin keeps representative thermal parameters** and the
    battery's torque-to-current gain; the checkup measures neither.
  - **The base profile is representative, not measured.** `LEKIWI_BASE`
    declares plausible support-polygon/mass/mount values and a 20 mm margin
    floor calibrated against the one observed tip-over; wheel-roller
    compliance, rocking resonance, and tracking overshoot are unmodeled (the
    floor carries their budget). Measure your unit's geometry to trust
    absolute margins; the pose *orderings* are robust.
  - **The plan vets, it does not optimize**: excitations are derated until
    safe, not designed for maximal Fisher information subject to the margin
    (the `design_probe` machinery exists for payloads; wiring it to the
    checkup is follow-up). Transit from an arbitrary start pose can be
    inherently marginal (retracting an extended arm) — the plan warns and
    tells the operator to support the arm rather than pretending it's safe.
  - **No backlash estimation** — no reversal/hysteresis probe exists; backlash
    is not measured or reported.
  - **No per-unit thermal fit** — the checkup inherits the thermal
    identifiability gap above (the short captures carry no usable thermal
    signal), so it reports no thermal parameters or margins.
  - **Capture is still the split handoff** — the checkup consumes capture
    files written on the unit (`scripts/lekiwi_commanded_capture.py`); it does
    not drive the bus in-process.
  - The **reference comparison is against one committed unit's fit**, not a
    fleet distribution; the dead-joint check is a coarse peak-to-peak
    amplitude ratio; the score formula (v1) is a triage heuristic for
    comparing runs of the same unit, not a calibrated cross-robot metric.
- **Workaround**: capture on the unit, run the checkup where JAX/MJX runs;
  treat `warn` gates as prompts to re-capture, not verdicts.

### Oracle surface (`jaxterity.oracle`)

- **Area**: capability sheets + feasibility verdicts
- **Status**: partial
- **What works**: `capability_sheet` (reach sweep, worst-pose static payload
  bound, fitted battery margin, per-field provenance, deterministic) and
  `assess` (proceed/refuse/uncertain with margins, binding constraint,
  measured-or-declared limits, honest `uncertain` on straddling estimates).
- **What doesn't**:
  - The payload bound is **static** — it ignores dynamic/inertial loads and
    link compliance; motion needs margin the sheet only warns about.
  - **No gripper-aperture field** yet (jaw-geometry extraction from the
    model is unimplemented); width limits must be supplied externally.
  - `assess` is arithmetic, not simulation — thermal cascades, tip-over,
    and duration effects belong to the twin rollout layer
    (`jaxterity.selfcheck`), which `assess` does not call yet.
  - Torque budgets for the zoo arms come from a supplied nominal value
    (the models carry no usable actuator force ranges); a fitted torque
    budget per unit is future work.
- **Workaround**: pass declared limits for quantities the sheet lacks; use
  `preflight`/`SafetyMonitor` for rollout-grade verdicts.

### Robot files from an untrusted upload

- **Area**: `jaxterity.robot.from_urdf_bytes`, `from_mjcf_bytes`, `read_archive`
- **Status**: known limitation
- **What works**: the bytes forms read only the bytes and members given; a
  reference that leaves the upload, DTD entities, MuJoCo plugins and attached
  sub-models are refused before MuJoCo sees the model, and every read is
  bounded (`UploadLimits`).
- **What doesn't**: the content of a mesh or texture member is not vetted:
  MuJoCo's own decoders parse it. A URDF's xacro is not expanded, and a mesh
  that is not a member is left out rather than drawn. `from_urdf` and
  `from_mjcf` (the path forms) follow includes and directories on disk, as
  before, and are for files you trust.
- **Workaround**: run the read in a process of its own when the members come
  from someone you do not trust, and keep `UploadLimits` as tight as your
  robots allow.

### A robot as a block in a diagram document

- **Area**: `jaxterity.robot.RobotBlock`, `jaxterity.robot.KINDS`, and
  Jaxonomy's model format (`model.json`)
- **Status**: partial
- **What works**: `RobotBlock(robot, q0, qd0)` is the robot's MJX forward
  dynamics as one Jaxonomy `LeafSystem`, the block a diagram holds:
  - **ports**: input `tau`, the generalised force per degree of freedom
    (length `nv`; N·m on a hinge, N on a slide), applied as MuJoCo's
    `qfrc_applied`; outputs `q` (length `nq`) and `qd` (length `nv`), read from
    the state with no feedthrough, so a controller can close the loop on them.
    Their widths are the robot's, not the kind's.
  - **parameters**: per link `<link>.mass`, `<link>.com` and
    `<link>.inertia_diag` (the principal moments), per moving joint
    `<joint>.damping`, `<joint>.friction` and `<joint>.armature`, SI, each a
    Jaxonomy dynamic parameter that gradients reach through `simulate`, so a new
    fit's values run the program compiled before them. Every moving joint keeps a
    dry-friction row (MJX otherwise keeps one only where the file gives a
    friction), its friction read at least at `FRICTION_FLOOR` (1e-30: MJX holds a
    row whose friction is exactly zero against the joint's motion): a fit given as
    the block's parameters moves it as one built with the fit, bit for bit, and a
    robot without friction moves as it did with no row: along 1 s of the SO-101
    falling from its reference pose its right-hand side and Jacobian differ only
    by rounding (2.3e-13), and Dopri5 and BDF at rtol 1e-10 each end within 2e-8
    rad of Dopri5 without the rows (`test/robot/test_robot_block_bdf.py`). A
    recording whose buffer fills keeps every k-th sample and then the run's
    last, at its end time, and gives k as `record_stride` (jaxonomy 3.6.0):
    BDF's 5,650-odd steps of that fall fill the default buffer, its rows are
    every fourth, and its last row is the end, 1.1e-8 rad from Dopri5's.
    A mass, COM, inertia or armature reaches what MuJoCo derives from it: the
    block computes each joint's and body's inverse weight at the reference pose
    (`dof_invweight0`, `body_invweight0`, as `mj_setConst` does) in its program
    from the dynamic values, so a value given as the parameter moves it as the
    robot built with the value does: on the SO-101's 1 s fall at rtol 1e-10 a
    mass, a COM and an armature bit for bit, an inertia to 2.4e-8 rad (its
    principal frame, found again from the built tensor, differs at 7e-15), where
    without them the same values ended 8.9e-4 to 1.8e-2 rad apart. Constants
    the forward dynamics do not read (`stat.meaninertia`, `dof_M0`,
    `body_subtreemass`) stay the built robot's.
    The full inertia tensor and its frame are structure, changed through
    `Robot.with_parameters` before the block is built.
  - **state**: continuous `[q, qd]`, from `q0` and `qd0` (MuJoCo's reference
    pose and zero velocity when not given).

  A model format names it by the kind `"jaxterity.Robot"` in `KINDS`, a table
  in code. `KINDS["jaxterity.Robot"].factory(resolve)` builds the block from a
  node's literals alone: `asset` (a reference the loader's own `resolve` turns
  into the upload's files), `format`, `filename`, `parameter_names` and
  `parameter_values` (two lists, as `with_parameters` takes them), `q0` and
  `qd0`; the robot is
  read with `from_urdf_bytes` / `from_mjcf_bytes`, never from a path. `KINDS`
  lists each kind's parameters and ports for a block table. On the SO-101 the
  block in a diagram follows the robot's own MJX step.
- **What doesn't**: Jaxonomy's strict loader (`load_model_strict`) takes kinds
  from its own closed table only, so a `model.json` naming `jaxterity.Robot` is
  refused there; loading one needs that loader to take kinds its caller
  supplies in code, a change to Jaxonomy. Its `core.MuJoCo` and
  `core.CustomLeafSystem` stay refused (they read a file or import code the
  document names), and a robot block written out from a diagram falls back to
  `core.CustomLeafSystem`. A block table generated from the kind tables needs
  a parameter type for an asset reference, and ports whose widths are read from
  the robot (`nv` in; `nq` and `nv` out) rather than fixed by the kind.
- **Workaround**: compose in Python: add a `RobotBlock` to a `DiagramBuilder`
  beside the controller blocks, or build it from a node's literals with
  `KINDS["jaxterity.Robot"].factory(resolve)(**literals)`.

### Attestation handle version is not carried in the handle string

- **Area**: `Robot.attestation_handle`, `Twin.attestation_handle`,
  `EvidenceRecord.content_hash`
- **Status**: known limitation
- **What works**: handles are version 3 (BLAKE3 over one canonical JSON
  document, recomputable from `attestation_document()`); a handle recorded
  under version 2 still verifies, and `verify_attestation_handle` /
  `verify_content_hash` report which version a handle matches.
- **What doesn't**: the handle is a bare 64-hex digest, so a stored handle
  does not say which algorithm version produced it; a verifier learns the
  version by recomputation, trying 3 then 2.
- **Workaround**: store `ALGORITHM_VERSION` beside the handle (the rolling
  `AttestationLog` records only the handle), or prefix handles with
  `blake3:` when exchanging them with other tools.

### Deployment to silicon (Jaxility)

- **Area**: the hand-off from a calibrated `Robot` to an embedded artifact
- **Status**: not yet implemented (in this repo)
- **What works**: the attestation handle that a calibrated `Robot` carries.
- **What doesn't**: Jaxterity does not itself produce embedded artifacts.
  Deployment is owned by **Jaxility** (the compiler / deployment factory,
  forthcoming), which consumes a calibrated Jaxterity model.
- **Workaround**: none — track the Jaxility repository for the deployment
  lane.
- **Tracking**: cross-repo; see the Jaxility project.

---

## Out of scope (by design, not a gap)

- **General-purpose simulation primitives.** `Diagram`, `Context`,
  `LeafSystem`, `simulate`, `fit_parameters`, `linearize`, the acausal
  layer, and the framework module are **imported from Jaxonomy**, not
  re-implemented here (see `AGENTS/DECISIONS.md` ADR-002). If you need a
  non-robotics simulation feature, it belongs upstream in Jaxonomy.
