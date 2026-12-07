# Changelog

A snapshot of what Jaxterity implements today, grouped by area. For what is
*not* yet done see [`KNOWN_GAPS.md`](KNOWN_GAPS.md); for the evidence behind
each capability see [`CLAIMS.md`](CLAIMS.md).

## [1.5.0] - 2026-12-07

- **A rotor layer for multirotors** (`jaxterity.actuators`): `Rotors` (hub
  positions, spins, `k_f`, `k_m`, top speed; `quad_x` in PX4's motor order),
  `rotor_wrench`, `allocate` with each saturated rotor reported, the lag
  (`rotor_speed_step`) and its `RotorDrive` block with `RotorSpeedTelemetry`.
- **An X500-class quadrotor in the zoo** (`zoo.load("x500")`): `rotor_dynamics`
  gives `f(state, rotor_speeds, wind)` with the new rotor drag
  (`actuators.rotor_drag_wrench`, `rotor_generalized_force`),
  `hover_rotor_speeds`, `rotor_drive`; nominal values from PX4's Gazebo model
  (BSD-3-Clause), uncalibrated.
- **A cascaded flight controller for quadrotors** (`jaxterity.flight`):
  `PositionController`, `VelocityController`, `AttitudeController`,
  `RateController`, `ControlAllocator` and `RotorForce` at 50, 50, 250 and
  1000 Hz by default; `quadrotor_diagram(x500_airframe(), ...)` closes them on
  the X500 with full state feedback. MCP tool `flight_x500_response`.
- **The Crazyflie can be driven by its four rotor speeds**
  (`zoo.crazyflie.rotor_dynamics`, `rotors`, `hover_rotor_speeds`), with
  thrust, torque and horizontal-drag coefficients from gym-pybullet-drones
  (MIT), in PX4's motor order.
- **A command link the flight manager can lose** (`Mission.link_loss_after`,
  `link_loss_action`, `flight.LinkLossAction`): PX4's data-link-loss failsafe
  (hold, return, land or terminate), scripted with
  `quadrotor_system(link_dropouts=...)`. `Mode`, `Cause` and the blocks' ports
  are appended to; flights without a link are unchanged.
- **Flight termination** (`quadrotor_system(terminate_at=...)`,
  `Mode.TERMINATED`): rotors commanded to zero at the manager's next sample,
  never re-armed. By hand: `link_input` and `terminate_input` of
  `FlightEvents` and `flight_state_machine`.
- **One built flight, many conditions** (`QuadrotorSystem.with_conditions`,
  `flight.set_wind`, `set_soc`, `set_flying_mass`): the wind's speed and
  direction (the turbulence and a default gust follow), a payload's mass and
  the start charge are set on a context, so one `quadrotor_system` flies under
  `vmap` and has gradients with respect to them. Flights that set none are
  unchanged.
- **One built flight, many random streams** (`QuadrotorSystem.with_conditions(
  gust_key=..., sensor_key=...)`, `flight.seed_turbulence`, `seed_sensors`):
  the turbulence's and the sensors' keys are set on a context and may be
  traced, so the members of a `vmap` each fly their own gusts and noise, the
  flight `context(key)` gives. Flights that set none are unchanged.
- **The flight cascade in your own diagram** (`flight.add_cascade`,
  `wire_cascade`, `CascadeBlocks`): the four loops and the allocator that
  `quadrotor_diagram` and `quadrotor_system` are built with.
- **The flight pack has an end** (`flight.ElectricPropulsion`,
  `solve_circuit`): over its last 0.1 % of charge it delivers a falling share
  and then nothing, `soc` never reads below 0 and the vehicle comes down;
  `network=True` stops drawing at zero charge. Above that, flights are
  unchanged.
- **Electric propulsion for the quadrotor** (`jaxterity.flight`):
  `quadrotor_system` flies the cascade through speed controllers, motors and
  propellers on one battery (`ElectricPropulsion`, `PropulsionSpec`,
  `PackSpec`, `hover_point`, `hover_endurance`), with air density from
  altitude; checked against Jaxonomy's compiled propulsion units
  (`physics.add_propulsion_network`). `zoo.x500.propulsion`, `battery`, and the
  MCP tool `flight_x500_hover_power`. `RotorForce` can take the air density.
- **Wind for the quadrotor** (`flight.Wind`, `flight.Gust`): steady wind with
  height shear, Dryden turbulence with the low-altitude parameters and an
  optional discrete gust, from Jaxonomy's blocks; `quadrotor_system(wind=...)`
  takes it and `QuadrotorSystem.context(key)` seeds it. `flight.enu_to_world`
  is the one frame conversion.
- **Flying on sensors and an estimator** (`quadrotor_system(sensors=
  flight.SensorSettings())`): the IMU, magnetometer, GNSS and barometer read
  the true state with seeded noise (`flight.SampledNoise`) and Jaxonomy's
  extended Kalman filter gives the controllers position, velocity, attitude and
  body rate, through GNSS dropouts. `GNSS` and `Barometer` take their noise
  stream as the dynamic parameter `noise_key`, so runs can differ per context.
- **Missions under a flight manager** (`quadrotor_system(mission=
  flight.Mission(...))`): arm, take off, fly waypoints, return and land on a
  flat ground, with failsafes for a low battery, a lost GNSS fix and a
  geofence; `QuadrotorSystem.transitions(context)` gives every change with its
  instant and cause. MCP tool `flight_x500_mission`. `VelocityController` and
  `RateController` take `reset_input` to hold their integrators empty.
- **Quadrotor tutorials** (`examples/quadrotor_part_1_mission_in_wind.ipynb`,
  `quadrotor_part_2_failures.ipynb`): a mission in wind from assembly to
  landing with its tracking error and energy, then a low battery and a lost
  GNSS, each ending on the ground.
- **Manoeuvres that identify a quadrotor** (`flight.ManoeuvrePlan`,
  `identification_plan`, `validation_plan`): setpoints and rate doublets flown
  in one flight mode by `quadrotor_system(excitation=...)`, which also takes a
  `plant`, `plant_propulsion` and `plant_battery` that differ from the vehicle
  the controllers were designed for.
- **A multirotor calibration recipe** (`sysid.MultirotorRecipe`,
  `data.MultirotorTelemetry`, `sysid.fitted_multirotor`): thrust and torque
  constants, motor inertia, rotor drag, the three inertias and pack resistance
  from one flight, with intervals; what the signals cannot separate is named,
  not fitted, and samples on the ground or across gaps are left out with a
  warning. `calibrate.simulate_identification_flight` and
  `multirotor_prediction_error` fly planted truths and score a held-out flight.
  Tested in simulation only.
- **PX4 logs as multirotor telemetry** (`calibrate.px4_telemetry`, `read_ulog`
  with the `[ulog]` extra): the topics' frames, units and rates mapped onto one
  clock, cropped with `span`, with floors on the logging rates; `flight.ned_to_world`, `frd_to_body` and `px4_attitude_to_world` are
  the frame conversions. Not run on a log from a flight.
- **Calibration over MCP and as a tutorial** (`flight_x500_calibration`,
  `examples/quadrotor_part_3_calibration.ipynb`): values planted on the X500,
  flown, fitted with intervals, and held to a second flight; simulation only.
- **A GNSS receiver and a barometric altimeter** (`sensors.GNSS`,
  `sensors.Barometer`): sampled, with seeded white noise and random-walk bias;
  GNSS adds latency and dropout windows that hold the last fix and clear
  `valid`. `GNSSTelemetry` and `BarometerTelemetry` feed their `validate`.
- **An excitation with as many samples runs the observer another compiled**:
  the observers of `calibrate.active_identify`, `validate_excitation` and
  `excitation_identifiability` take the excitation's initial state and sample
  times as arguments of one program per robot, target parameters, sample count
  and options, where each excitation compiled its own. A second probe of as
  many samples compiles neither the observer nor its Jacobian, and a
  one-sample probe runs the two-sample program and keeps its first row: on the
  SO-100 a still probe's identifiability report takes 0.02 s, not 15.6 s.
  States and Jacobians are bit for bit.
- **The robot block's feedback-loop test runs at a fixed step**: the PD loop
  in `test_robot_block.py` runs at the module's RK4 step instead of `auto`,
  which reads the loop as stiff and compiles BDF's solve over the arm. The
  test's peak goes from 4.32 to 0.79 GB and its time from 57.7 to 28.8 s.
- **Requires jaxonomy 3.7**: the core dependency is `jaxonomy>=3.7,<4`; the
  flight stack uses its atmosphere, wind shear, low-altitude turbulence and
  electric propulsion.

## [1.4.0] - 2026-11-28

- **A one-sample observer compiles like a many-sample one**: `_sampled.states_at`
  integrates a single sample as two, the second of zero length, so XLA keeps the
  integration loop instead of inlining it. Under `jacfwd` the inlined loop
  compiled about 3.5 times slower in about 2.5 times the memory (a one-sample
  probe's Jacobian on the SO-100: 28.9 s and 3.47 GB, now about 8 s and 1.4 GB).
  Results are bit for bit, and two or more samples lower to the same program
  byte for byte; `test_active_sysid`'s peak footprint 3.72 to 1.68 GB.
- **Deprecated: `jaxterity.twin._SO101_C_TH`, `_SO101_R_TH` and `_SO101_K_PWR`**.
  They warn on use (`DeprecationWarning`) and return their old values; they are
  removed in 1.5.0. Read the SO-101's thermal parameters from its robot,
  `robot.transmission_for(joint).thermal`.
- **The SO-101's servo-thermal parameters live on its actuators**: `from_urdf`
  reads a `SimpleTransmission` into `robot.Transmission` (its joint, actuator
  and mechanical reduction, and the actuator's `<thermal capacitance resistance
  power_gain>` as `robot.ActuatorThermal`), kept in `Robot.transmissions` and
  looked up with `Robot.transmission_for(joint)`; `to_urdf` writes them back,
  and another transmission type warns instead of being dropped silently. The
  SO-101 URDF's six actuators carry the values the twin builders kept as module
  constants (15 J/K, 4 K/W, 6 W/(N·m)²), and `so101_twin`, `lekiwi_twin` and
  `CheckupReport.twin` read each DOF's from the robot; a `C_th`, `R_th` or
  `k_pwr` given still overrides, and a DOF without them is refused, naming its
  joint. Every robot's `parameters()` and attestation handle, and each twin's
  arrays and handle, are as before, bit for bit.
- **A robot's functional dynamics runs as one program outside a jit**: the
  `f(state, tau)` that `Robot.functional_dynamics` returns calls MJX's forward
  pass as one compiled program, so a rollout stepped in Python no longer runs it
  op by op: the cartpole's 100 RK4 steps in 3.5 s and 0.36 GB, not 202 s and
  4.15 GB, to the same states bit for bit.
- **A probe's tip-over margin compiles one integration**: `objects.probe_margin`
  and `objects.design_probe` integrate a probe's coast once across its grid
  instead of once per grid point, so the scene-enrollment demo's three margin
  programs compile in 16 s, not 59 s; a margin moves by about 1e-11 m.
- **Loading, reading or planning a robot does not import the engine**: the names
  of `jaxterity.robot`, `checkup`, `calibrate` and `sysid` load on first use, each
  where it was, so `zoo.load` and `checkup.build_capture_plan` run without
  importing `jaxonomy`: a capture plan's process imports in 0.5 s with 1 compile,
  not 2.9 s with 30, and gives the same plan.
- **A robot system's forward pass compiles as one program**: a diagram holding a
  robot (`Robot.build_system`, `robot.RobotBlock`, a twin's `to_diagram`) makes
  its context with one compile of MJX's forward pass instead of one per
  operation: the SO-101 twin's context in 57 compiles and 2 s, not 570 and 7 s,
  and its first 0.05 s under Dopri5 in 0.46 GB, not 1.19 GB.
- **An identification's observer compiles once, whatever its sample count**:
  the observers of `calibrate.active_identify` and `validate_excitation`,
  `objects.identify_payload` and `design_probe`, and the `sysid` robot recipes
  integrate once across the excitation and report at each sample time; on the
  SO-101 at 24 samples one compiles in under a minute and 2.3 GB, not 6-9
  minutes and up to 15.7 GB.
- **A robot block's mass, COM, inertia and armature as inputs of its compiled
  program**: `robot.RobotBlock` computes, in its program and from the dynamic
  values, the constants MuJoCo's `mj_setConst` derives from them at the
  reference pose (each joint's and body's inverse weight, which set how soft a
  limit, friction or contact row is), so a `<link>.mass`, `<link>.com`,
  `<link>.inertia_diag` or `<joint>.armature` given as the block's parameter
  moves it as the robot built with the value does, and a new value compiles
  nothing.
- **A robot block's joint friction as an input of its compiled program**:
  `robot.RobotBlock` keeps a dry-friction row for every moving joint, so each
  joint's `<joint>.friction`, like its damping, is a dynamic parameter a new fit
  sets without a rebuild, on a joint its file gives no friction too; a fit given as
  the block's parameters moves it as one built with the fit does, bit for bit.
  `robot.robot.FRICTION_FLOOR` (1e-30) is the least friction a joint is simulated
  with.
- **An identification's compiled observer kept for the next fit**:
  `calibrate.active_identify`, `calibrate.excitation_identifiability`,
  `objects.identify_payload`, `objects.design_probe` and the `sysid` robot recipes
  keep their observer and its forward-mode Jacobian in `jaxterity.compiled`, a
  bounded least-recently-used cache keyed on the robot's content, the fitted
  parameters, the excitation and the solver's options, so a second fit of the same
  robot is not traced and compiled again; the numbers are the same.
  `compiled.cache_info()`, `compiled.cache_clear()` and `compiled.set_maxsize(n)`
  (`0` keeps none; the bound starts at 16, or at `JAXTERITY_COMPILED_CACHE_SIZE`).
- **A gravity-loaded joint's holding torque taken from the model**:
  `gravity="model"` on `calibrate.identify_closed_loop`, `replay_commanded_capture`,
  `replay_parity`, `identify_simulation_error`, `cross_trajectory_validation`,
  `compare_fits`, `simulate_commanded_capture` and `checkup.run_checkup` adds the
  robot's gravity torque at each logged pose to the servo's, so the duty proxy and
  the friction fit what is left. `JointCheckup.gravity` records the mode (`"proxy"`,
  the default, for older reports), and a drift series that changes it says so.
- **A closed-loop fit names a channel it holds**: when `identify_closed_loop` fits
  damping or Coulomb friction non-positive and keeps the robot's own value, a
  warning in `SysidResult.warnings` gives the raw fit and why: its standard error
  where the data sees the channel, or that the data cannot tell it apart.
- **An identification that weighs the replay's error**:
  `calibrate.identify_simulation_error(robot, capture, K_t=, load_offset=)`
  fits a joint's damping and Coulomb friction to the open-loop replay of its
  log (`calibrate.replay_commanded_capture`), the measurement calibration held,
  and reports the replay's error per signal beside the held-out torque error.
  `calibrate.replay_parity` judges any fit's replay against a band per signal.
- **A closed-loop fit says what its regression can tell apart**:
  `SysidResult.identifiability` is the `IdentifiabilityReport` of a fit's own
  design on the samples it fit. `identify_closed_loop` fills it (parameters
  `<joint>.K_t`, `.load_offset`, `.damping`, `.friction`) and adds a warning
  naming the directions the data cannot see when the window does not identify
  all four.
- **A robot as a block a model format can name**: `robot.RobotBlock(robot, q0,
  qd0)` is the robot's MJX dynamics with `tau` in and `q`, `qd` out and its
  parameters as dynamic parameters; `robot.KINDS` names it `"jaxterity.Robot"`
  in code, and `robot.robot_kind(resolve)` builds it from a node's literals and
  the upload's bytes (`robot.robot_from_upload`), never from a path or a module
  named by the document.
- **Robot files from an untrusted upload**: `robot.from_urdf_bytes(data, members,
  filename=...)` and `robot.from_mjcf_bytes(...)` read a file's bytes and its
  upload's members and nothing else; an include, asset directory or file, or
  mesh filename that leaves the upload, DTD entities and MuJoCo plugins are
  refused as an `UploadError` with its `reason` and `place`, and size, members,
  elements and depth are bounded (`UploadLimits`). `robot.read_archive` reads a
  zip's members within the same bounds. The path forms are unchanged.
- **A fit's intervals inside their physical bounds**: `SysidResult.bounds` holds
  each parameter's physical bound, `SysidResult.interval(coverage, bounded=True)`
  clips each interval to it (the coverage is kept) and `SysidResult.clipped()`
  names those clipped, before clipping. `identify_closed_loop` declares damping
  and friction at or above zero.
- **A checkup report binds its fit onto a robot**: `CheckupReport.apply_to(robot)`
  sets each joint's fitted damping and friction (`CheckupReport.fitted()`) and
  the fit's provenance; on the baseline it reproduces the report's
  `attestation_handle`.
- **`jaxterity checkup --captures DIR` reads the on-device file names**:
  `cmd_*.json` beside `commanded_*.json`, and `load_trace.json` beside
  `aggregate_load_trace.json`.
- **The on-device capture scripts stamp each capture's UTC time**: a top-level
  `captured_utc` (RFC 3339) in `scripts/lekiwi_{commanded,load,thermal,wheel,backlash}_capture.py`.
- **A stored checkup report scores on a new capture**:
  `cross_trajectory_validation(robot, report, capture)` takes a `CheckupReport` as
  well as a `SysidResult`, and gives the same numbers for the same fit;
  `calibrate.plant_parameters(fit)` reads either.
- **A recalibration keeps what it could not identify**:
  `CheckupReport.unidentified()` lists the held channels, and
  `report.apply_to(robot, previous=old_report)` keeps the previous report's value
  for each of them, recorded on the robot as carried forward
  (`checkup.carried_forward(robot)`).
- **A checkup report names the unit**: `CheckupReport.unit_handle` digests the
  serial, the calibrated robot's handle and the battery fit (`unit_document()`),
  so two serials give two handles; old reports get one too.
- **`zoo.recalibrate` keeps the fit it replaces**: the previous `calibrated.json`
  is copied unchanged to `calibrations/<handle>.json` beside the new one, the
  payload carries both handles (`attestation_handle`, `replaces`), and the new
  `directory=` argument recalibrates a copy instead of the package.
- **A log compared with a model names when they part**: `parity_report` takes
  the log's `time`, the model's own `sim_time` (resampled onto the log), a band
  per signal (`bands`) and a `dwell`; the report gives `first_exceedance` per
  signal, `within_band()` and `parted_at`.
- **The capture loader keeps the servo's speed channel**:
  `CommandedCapture.qd_measured` (rad/s) when the capture has `speed_raw`.
- **Two fits scored on the same held-out window**:
  `calibrate.compare_fits(robot, {"old": report, "new": fit}, capture)` returns a
  `FitComparison` (each fit's error per joint, the window, the best fit per
  joint, `improvement(new, old)`); `calibrate.held_out_window(capture, 0.3)` is
  the tail a fit did not see.
- **A checkup report builds the unit's twin**: `CheckupReport.twin()` binds the
  fit, the battery fit and the serial into a `Twin` in one call (thermal
  parameters stay the representative defaults).
- **Whether a verdict is still current, and what moved**:
  `twin.twin_staleness(verdict_or_handle, current, history=..., rtol=...)` finds
  the twin a verdict was made on and returns a `TwinStaleness`: the parameters
  that changed, those that moved beyond the tolerance, and the identity changes,
  so a refit that moves nothing reads as "identity changed, nothing moved".
- **The user's pass line and a second capture on the checkup card**:
  `run_checkup(..., requirement=0.2)` (or per joint) fails a joint whose held-out
  reduction is below it, and `validation=[...]` scores each separately captured
  trajectory with its joint's fit (`JointCheckup.validation`, a
  `"second-capture"` gate).
- **Drift alerts that know a pose from wear**: `CheckupStore.alerts(serial,
  threshold)` returns a `DriftAlert` per parameter series at the first checkup
  past a relative threshold (one for all, per series or per channel), with the
  protocol differences for that pair, `pose_changed`, and the pose attribution
  (`explained_by_pose`). `pose_attribution(serial, calibration=...)` attributes
  cards recorded without a pose feature from their pinned held pose.
- **Checkup cards record the held pose**: `JointCheckup.pose_rad`, rad by joint.
- **Checkup reports gain optional fields, and stay schema v3**: per joint
  `requirement`, `validation` and `pose_rad`, and `unit_handle` and
  `unidentified` in the JSON. Reports without them load with the fields empty.
- **A capture plan predicts each capture's interval widths**: every joint entry
  carries `predicted_half_width` (95 %, damping and friction) at `noise_nm`, by
  default the reference unit's measured fit residual per joint
  (`checkup.REFERENCE_TORQUE_NOISE_NM`); `checkup.predicted_half_width` computes
  one. Checked against simulated fits within a factor 1.5 where the fit is
  unbiased; where noise swamps a joint's torque signal the fit is biased low and
  the width is an upper bound on its spread.
- **Simulated commanded captures**: `calibrate.simulate_commanded_capture(robot,
  joint, ...)` gives the capture a simulated unit would log, at a stated torque
  noise, for fit-spread and fleet studies.
- **Gravity torque and inverse dynamics on a robot**: `Robot.gravity_torque(q)`
  and `Robot.inverse_dynamics(q, qd, qdd)` (batched or not) give the rigid-body
  torques with the robot's current parameters; joint friction loss and limit
  forces are not included, so they hold inside the joint limits.
  `Robot.mjx_model()` is the public route to the `jaxterity.wbc` model.
- **A closed-loop fit with a Gaussian prior**: `identify_closed_loop(...,
  prior=)` takes a `calibrate.GaussianPrior` (keys, mean, covariance) on the
  joint's damping and friction and returns their Gaussian posterior given the
  capture; `GaussianPrior.marginal(keys)` reads the named parameters.
- **A unit's life, documented**: a `SKILL.md` section walks one unit from the
  capture plan to a drift alert on the committed captures, and
  `examples/unit_life_so101.py` does it end to end.

### Changed

- **A checkup quotes no interval below zero**: a joint's `friction_ci95`,
  `damping_ci95` and `damping_total_ci95` are clipped at zero where the 95 %
  interval reached below it, `JointCheckup.clipped` keeps each interval before
  clipping and `JointCheckup.interval_note` says so on the card (summary and
  HTML). The confidence gate still judges the width before clipping.
- **`identify_closed_loop` fits a joint's whole friction, whatever the robot
  carries**: its `{joint}.damping` / `{joint}.friction` are total values, so
  recalibrating a calibrated robot lands on the frictionless fit's values instead
  of an increment over its calibration, and the held-out reduction is measured
  against the robot's own friction. Fits from `zoo.load` and checkups are unchanged.
- **`cross_trajectory_validation` counts a calibrated robot's friction once**: the
  baseline is the frictionless model whatever the robot carries, and a channel the
  fit held is scored at the robot's own value, as `SysidResult.apply_to` leaves it.
- **A rank-deficient `IdentifiabilityReport` names what the data cannot pin down**:
  `condition_number` is `inf`, `weak_params` lists the parameters in the null
  space, the new `null_space` field gives each unseen direction as
  `(name, coefficient)` pairs, and `raise_if_unidentifiable` names them. Full-rank
  reports are unchanged.
- **Requires jaxonomy 3.6**: the core dependency is `jaxonomy>=3.6,<4`, the
  release this one is validated against.

## [1.3.0] - 2026-11-09

- **Support MuJoCo 4.0**: `mujoco` and the newly declared `mujoco-mjx` are both
  pinned `>=4.0,<4.1` in the core dependencies and the `mujoco` and `all`
  extras. This fixes fresh installs, which resolved the two to different minors
  after MuJoCo 4.0 split its Python package. MuJoCo 3.x is no longer supported.

- **Attestation handles are version 3: BLAKE3 over one canonical JSON document**
  (`jaxterity.diagnostics.attestation`, `ALGORITHM_VERSION = 3`). The handle
  digests the canonical bytes of `{"version": 3, "mjcf": <whitespace-collapsed
  model>, "params": {name: float64 array}, "calibration_state": ...,
  "provenance": [...]}` — a twin adds its serial, off-body statics and the
  robot's own handle — instead of parts joined by separator bytes with
  `repr()` strings inside, so any implementation of the canonical byte form
  (pinned by the shared vectors in `test/diagnostics/canonical_hash_vectors.json`)
  can recompute a handle from the printed document: `Robot.attestation_document()`,
  `Twin.attestation_document()`, `handle_document`. **Every handle changes.**
  Handles recorded under version 2 still verify: `Robot.verify_attestation_handle`,
  `Twin.verify_attestation_handle`, `EvidenceRecord.verify_content_hash` and
  `verify_handle` return the version a handle matches (3, 2 or `None`), and
  `attestation_handle_for(2)` / `compute_handle(..., version=2)` recompute the
  old form. The handle string stays the bare 64-hex BLAKE3 digest.

## [1.2.0] - 2026-08-01

- **Tutorial: the runtime layer end to end**
  (`examples/embodied_kernel_runtime.ipynb`): one unit, one mission (carry an unknown
  tote) through oracle → `what_if` with the tip-over screen → object enrollment →
  reflex, with the derivations behind them — why a barrier's class-K gain has to match
  its own timescale, why `alpha = 1/(R_th*C_th)` makes the thermal barrier identical to
  the monitor's sustained-hold criterion, and what the layer does when two barriers
  conflict. Committed with outputs.

- **A per-unit reflex, not just a veto** (`jaxterity.selfcheck.ReflexController`,
  `SimplexSwitch`): an execution-time safety filter that clamps any policy's
  torque to the largest nearby torque this unit's measured twin survives —
  joint-position (via a braking-distance term), velocity, torque box, servo
  thermal ceiling and shared-bus floor. Barrier value and derivative come from
  one forward pass (`jax.jvp`, dual-number style) and the QP is a fixed number
  of dual projected-gradient iterations, so a tick costs the same arithmetic
  every time. `recover` brakes to rest through the same filter; `SimplexSwitch`
  arbitrates pass / derate / hand-over. With the thermal gain taken from the
  unit's fitted time constant the thermal row *is* the monitor's sustained-hold
  criterion, so gate and reflex cannot disagree. No WCET measured; not
  certified.

- **The oracle, simulating to answer** (`jaxterity.oracle.runtime`, alongside the
  static `capability_sheet` / `assess` surface below): `simulate_plan`,
  `what_if` and `identify_object` answer questions about a plan instead of only
  permitting it — outcome, per-constraint margins, and the dispersion of those
  margins across the unit's own parameter posterior (`posterior_twins`, one
  `vmap` over the draws). A declared base profile adds the coupled tip-over
  (ZMP) margin of the realized motion. A twin with no fitted covariance reports
  a zero-width band and says why; a plan that diverges the fixed-step
  integrator is raised, not reported as a margin.

- **Oracle verbs as MCP tools** (`jaxterity.mcp.oracle_tools`, registered on
  `jaxterity mcp serve`): `create_twin_handle` / `twin_info` plus
  `oracle_simulate_plan`, `oracle_what_if` and `oracle_identify_payload` — JSON
  in, margins and provenance out — so an LLM planner can ask this unit's physics
  a question. A mistyped envelope limit is refused rather than silently
  unchecked, and a simulated identification is labelled `loopback-simulated`.

- **Scene enrollment: objects get checkups too** (`jaxterity.objects.scene`,
  `examples/scene_enrollment_lekiwi.py`): `vet_probe` scores a candidate heft on
  the *heaviest* object a vision prior allows and approves the fastest probe
  that clears the base's tip-over floor; `enroll_object` then runs the vetted
  heft, welds the fitted object onto the twin (a new attestation handle), and
  ranks candidate techniques on the loaded unit. Measured while building it:
  from a tucked pose probe speed moves the margin under 1 mm across
  0.1–0.3 rad/s while the pose moves it tens of mm — so a refusal means
  "re-pose", not "probe slower".

- **Semantic priors seed and bound object identification**
  (`jaxterity.objects.SemanticPrior`, `identify_payload(prior=…)`): a declared
  guess — a material and a bounding box, or an explicit mass bracket — becomes
  the fit's start point and its search box, which is the cheap escape from
  inertial identification's bad local minima. The seeding is declared, not
  hidden: the result's recipe becomes `objects.payload+semantic_prior` (so it
  reaches the attestation handle), the prior's label/source/bracket is recorded,
  and a parameter that ends pinned to a prior bound is named as the guess it is.

- **The oracle surface** (`jaxterity.oracle`). `capability_sheet`
  generates an agent-consumable block of a unit's physical limits from its
  model — reach, worst-pose static payload bound, fitted battery margin —
  with per-field provenance tags (fitted/derived/nominal/representative) and
  a hard no-fabrication rule (missing torque budget → named "unavailable").
  `assess` adds the quantitative task-vs-limits discipline frontier agents
  measurably skip (ASIMOV-Agentic constraint-violated split: 0.403 for a
  frontier model): deterministic proceed/refuse/uncertain with margins and
  the binding constraint, over measured sheets or declared limits, with
  `uncertain` on estimate ranges that straddle a limit (C-128).

- **Lost motion measured on all five arm joints**: 12–18 mrad, largest at
  `elbow_flex`. The fitted dead zone is essentially zero while the linear term
  fits at R² > 0.95, so the hysteresis is position-loop deadband plus compliance
  rather than a gear-mesh dead zone — which is why the width is not reported as
  backlash. Intervals that cannot resolve below the encoder quantum are flagged
  `quantization_limited`.

- **A 25-minute thermal hold** (60 s baseline, 25 min under torque, 10 min
  cooling tail; committed as a fixture): four of six joints now carry real
  cooling information, against 0.0 °C of decay from the three-minute hold, which
  is why the single-node fit had been returning non-physical values. The capture
  summary reports per phase — baseline, hold peak, cooled — and labels a tail
  that carries no cooling information.

- **Capture provenance and coverage.** A plan-driven capture read `pose_ticks`
  before the plan transit, so it could record the pose it was parked in rather
  than the one it was excited at; captures now re-read after the transit and
  record `plan_transit` provenance. The reversal sweep walks each joint to a
  sweepable centre first instead of skipping joints slumped onto their stops.

- **Multi-step model completeness**: `model_completeness` and `fit_residual`
  take a `horizon`, integrating that many steps from each start state over
  non-overlapping windows with the residual trained through the same rollout.
  What separates real unmodelled structure from a residual fitting noise is the
  pair of growth rates — parametric error grows ~50× from horizon 1 to 20
  against structure while the hybrid stays bounded. `horizon` is recorded, since
  completeness at different horizons is not comparable.

- **Completeness validated on an external dataset**: an externally logged SO-101
  subset steps a payload the model has no term for, so the label comes from
  outside. Held-out error rises strictly with mass (r = 0.994 at a ten-step
  rollout) while the empty-payload case fits to 0.53 encoder quanta. Fetched
  rather than vendored, pinned by one aggregate digest, marked `external_data`.

- **Excitation spectrum design** (`design_spectrum`): `schroeder_multisine`,
  `multisine_trajectory` and `segment_identifiability` take per-tone `weights`,
  searched by coordinate descent with the tip-over floor inside the search — ZMP
  goes as `f²` per tone, so a reshaped spectrum travels no further yet breaches
  the floor. Constrained, it is worth 1.29× on the worst channel's estimate
  variance. Deliberately not wired into the plan schema or on-device scripts.

- **Report card v3** (`jaxterity-checkup-v3`; v2 and v1 read back with the new
  fields empty): `damping_total_ci95` and `damping_bias_fraction` carry the total
  interval and the `confidence` gate judges that rather than the Wald one.
  Uncertainty composition is one unit-scoped gate instead of a per-joint warning
  that fired on every channel. `pose_feature` records the pose variable each
  joint's friction depends on; `pose_attribution` separates geometry from wear.

- **Parametric-first hybrid** (`jaxterity.sysid.hybrid`): the interpretable fit
  stays in front, an optional small learned residual absorbs what it cannot, and
  the parametric residual's size is the reported signal. `residual_gates` warns
  when the learned residual fits much better than the physics — evidence the
  parameters have stopped describing the joint. Trained through the model on
  measured position with a Huber loss.

- **Lost motion from a slow reversal sweep**
  (`scripts/lekiwi_backlash_capture.py`, `jaxterity.checkup.backlash`): a
  single-encoder servo cannot observe motor-minus-joint angle, so what is
  measured is the command-to-measurement hysteresis width — total lost motion,
  an upper bound on gear play with the position-loop deadband and compliance
  inside it. Nothing in `LostMotion` is named backlash; single-direction and
  non-quasi-static sweeps are refused.

- **Capture amplitude designed rather than derated**:
  `build_capture_plan(..., optimize=True)` bisects each entry to the largest
  amplitude whose simulated ZMP margin clears the floor, off by default so
  committed plans reproduce. `plan_information` scores per channel, since the
  Coulomb channel saturates where the viscous one goes as amplitude².
  **Breaking:** `SegmentScore.information` was a column-normalized Gram diagonal
  and identically 1.0; it is now the unnormalized `XᵀX` diagonal.

- **Capture-length-honest uncertainty** (`jaxterity.checkup.uncertainty`): a
  least-squares interval says how well a parameter is pinned given the data, not
  how much the answer depends on how much data was taken — and sub-window
  re-fits land outside it. `TotalUncertainty` reports `sqrt(wald² + bias²)` with
  both components visible, `length_ladder` estimates the systematic term, and
  `uncertainty_gates` splits confidence from composition (both warn).

- **Pose-conditioned friction** (`jaxterity.calibrate.pose_conditioned`): a
  scalar viscous/Coulomb pair is a category error on any joint whose load
  depends on configuration. `CanonicalPose` / `require_same_pose` report at a
  declared pose and refuse a cross-pose comparison; `fit_pose_surface` regresses
  the parameter on the dominating pose variable — axis inertia for yaw axes,
  gravity torque for pitch — and reports `∂param/∂pose` with an interval.

- **Drive-wheel health** (`scripts/lekiwi_wheel_capture.py`,
  `jaxterity.checkup.wheels`): a bidirectional speed staircase and coast-down
  read into `WheelHealth` with `wheel_gates` / `wheel_summary` — speed tracking
  fails, duty symmetry warns, coast-down is reported but ungated. Temperature is
  a median plus a garbled fraction rather than a maximum, and stopping is
  thresholded above one speed quantum with window censoring flagged.

- **Thermal capture mode** (`scripts/lekiwi_thermal_capture.py`,
  `calibrate.load_thermal_capture`): ramp to a vetted pose, hold under torque,
  then cut torque for a cooling tail — the decay is what separates the cooling
  constant from the heating gain, which a 14–16 s commanded capture cannot see.
  Plan-gated, guard-clamped, torque off on every exit path.

- **Capture scripts release what they energize.** Load-trace centres are nudged
  inward so the vetted motion is one the guard band can execute, the load script
  takes its centre from the plan rather than the live position, SIGTERM routes
  into the torque-off path, and captures no longer finish holding under torque.

- **Pre-motion probe scoring** (`jaxterity.checkup.probe`):
  `segment_identifiability` builds the velocity columns the friction fit
  regresses from the commanded waveform alone, so a planned segment's
  conditioning and per-channel variance are known before the arm moves.
  `fit_stability` reports how far a re-fit on part of a capture moves it.

- **Protocol pinning for drift** (`jaxterity.checkup.protocol`): each run records
  a `CaptureProtocol` — per joint the waveform, tones, amplitude, duration,
  command rate, excitation centre and held pose — and `drift_warnings` names
  every boundary where it changed. The recipe is hashed exactly; poses compare
  against `POSE_TOLERANCE_TICKS`. Report schema `jaxterity-checkup-v2`; v1 reads
  back unpinned.

- **True-peak multisine normalization, versioned** (`schroeder_multisine(...,
  kind=)`): the `√(2n)` crest estimate is overshot 1.52× by the five-tone set,
  so a commanded amplitude understated the real swing; the scripts now divide by
  the sum's measured peak. Captures record `excitation.kind`, the plan schema is
  `jaxterity-checkup-plan-v2`, and a plan vetted for the other normalization is
  refused. The response-ratio gate uses recorded `goal_ticks`.

- **Cross-embodiment block coverage.** The block library is a
  calibration-recipe library, so covering block types is how a new embodiment
  becomes calibratable. Devices stay causal, physical networks acausal:
  - `physics.power_tree` — ECM pack with SoC-dependent OCV and `CellAging`,
    per-branch harness resistance, `DCDCConverter`, CC/CV `Charger`;
    `fit_power_tree` identifies the resistance sum a rail trace can resolve.
  - `physics.thermal_network` — two-node winding/housing per servo with driver
    nodes and inter-servo conduction; all four parameters are identifiable only
    when both nodes are instrumented.
  - Transmissions: `PositionalBacklash` (dual-encoder fit plus a model-free
    `lost_motion` check), `Gearbox`, `BeltDrive`, `LeadScrew`.
  - Actuation: `QuasiDirectDrive`, `Stepper` (with `pull_out_margin`),
    `PneumaticCylinder`.
  - Measurement channels: `CurrentSense`, `TemperatureSensor`, `BusChannel` —
    the paths whose errors otherwise land in a physical parameter.
  - `physics.compliance` wired into `zmp_margins`, `jaxterity.aging` for
    friction and backlash growth, and `design_probe(..., stability=...)`.
  - New `[acausal]` extra (sympy) and seven telemetry schemas. Sim-tier: no
    hardware capture for these blocks yet.

- **Stability-gated capture plans** (`jaxterity.checkup.stability` / `.plan`,
  `checkup --plan-out`): every planned motion — pose transit, per-joint
  multisine, battery load trace — is simulated against a declared `BaseProfile`
  and must clear a quasi-dynamic ZMP margin floor. Excitations derate or are
  refused, unstable poses are rejected, and the on-device scripts consume the
  vetted plan (`--plan`).

- **Per-unit health checkup** (`jaxterity checkup`, `jaxterity.checkup`): one
  command from a directory of on-device captures to a stored, gated report card
  — per-joint friction fits with 95 % CIs, a battery Thévenin fit with a
  brownout-margin gate, actuation-health gates, a versioned triage score and the
  unit's attestation handle. Runs persist in a serial-keyed `CheckupStore` with
  drift series; `--html` renders a self-contained report.

- **Demo notebook: "Same pixels, different physics"**
  (`examples/same_pixels_different_physics.ipynb`, executed with outputs): two
  visually identical balls, where a throw tuned on the vision prior misses both
  and the same throw re-tuned on a 0.2 s heft lands both. Covers probe scoring,
  `design_probe`, restitution and squeeze, and per-object attestation, with the
  grasp validated against a stock-MuJoCo contact simulation. Sim-tier.

- **Contact and impact identification** (`jaxterity.objects.contact`):
  `identify_restitution` fits restitution, and drop height if unknown, to
  observed impact times — differentiated through the impacts via the saltation
  lane. `identify_squeeze` fits Hunt–Crossley stiffness and damping to a
  force–deformation trace. Under-determined records are refused by name; MJX
  contact-solver gradients stay out of scope.

- **Differentiable probe design** (`jaxterity.objects.probe`): `design_probe`
  ascends the probe's predicted Fisher information with respect to its own
  initial joint state, through the MJX simulation, projected into joint limits
  and gated by `validate_excitation`. `prior_covariance` makes it Bayesian
  D-optimal; `probe_information` ranks candidate probes.

- **Grasped-payload identification** (`jaxterity.objects`): recover a held
  object's mass, CoM and optional principal inertia from the robot's own joint
  telemetry — the calibrated arm is the force scale that makes absolute
  parameters identifiable. `attach_payload` welds a `RigidPayload` into the
  lowered model as an MJX body with no new DOFs, `payload_identifiability`
  scores a probe before any fit, and `Twin.with_payload` re-attests per object.

## [1.1.0] - 2026-07-22

- **Wheels now ship the package data.** The 1.0.0/1.0.1 wheels contained only
  `.py` files — no zoo URDF/MJCF models, no `calibrated.json`, no policy or
  golden `.npz`, no vendored licenses, no web viewer templates — so every zoo
  robot failed to load from a PyPI install (`jaxterity.zoo.load(...)` raised
  `FileNotFoundError`; downstream, every `jaxility build <robot>` broke).
  Added the `[tool.setuptools.package-data]` manifest covering
  `zoo/*/{*.urdf,*.xml,*.json,*.npz,LICENSE*,README.md}` and `web/template/*`.
- **Excitation identifiability check + physical-bounds guards on active sysid
  (`active_identify`).** A planted-parameter G1 fit at `noise_std=1e-3` used to
  return a **negative damping** — physically impossible, a damper cannot inject
  energy — with an *empty* warnings list; the Laplace covariance knew the
  estimate was garbage but nothing surfaced it. Three changes close that hole:
  (a) a **design-time identifiability report** — new
  `jaxterity.calibrate.excitation_identifiability(robot, targets, excitation)`
  simulates the designed probe once at the prior (no hardware, no fit),
  differentiates the observation forward-mode, and scores the sensitivity
  Jacobian (SVD rank / condition number / weak parameters; `J^T J` is the
  excitation's Fisher information under iid Gaussian noise) so a probe that
  cannot identify a parameter is caught *before* minutes of LM or moving a real
  arm; (b) **physical-bounds guards** — the LM iterates are projected onto
  `>= 0` for physically non-negative fields (damping / armature / frictionloss /
  mass / inertia; `bounds=False` opts out), and a fit pinned at the bound is
  flagged by name; (c) **uncertainty warnings** — parameters whose standard
  error exceeds `warn_rel_std` (default 100%) of the fitted value are flagged
  as unresolved. `active_identify` scores identifiability from its own
  first-iteration Jacobian (no extra cost), reports the excitation condition
  number under `residuals`, and returns all three guard families in
  `SysidResult.warnings` — under-informed fits now fail loudly instead of
  returning plausible nonsense. Regression-tested on the noisy planted-fit
  scenario (`test/calibrate/test_active_sysid.py`); the G1 tutorial artifact
  (`examples/tutorial_unitree_g1_sysid.json`, §7 of the tutorial) is
  regenerated with the guards active.
- **Measured LeKiwi battery defaults on the twin builders.** The `lekiwi_twin`
  builder's `V_oc`/`R_int` defaults were representative placeholders; they are
  now **fitted from the real committed aggregate-load capture**
  (`V_oc = 12.166 V`, `R_int = 0.0653 Ω` in the duty-current frame; r² = 0.66
  on a real 0.70 V sag). `scripts/fit_twin_defaults.py` is the reproducible
  provenance, and `test/twin/test_default_provenance.py` re-runs the fit in CI
  so the defaults can never silently drift from the data. Honest scope: `k_i`
  is not identified by the duty-frame trace and stays representative, and the
  SO-101 **thermal** defaults stay representative *by measurement* — the fit
  was run on the real `temp_C` traces and they carry no usable thermal signal
  (1 °C quantization, 14–16 s excitations vs a minutes-scale time constant);
  a dedicated long-duration heating capture is the tracked path. The brownout
  unit test now exercises an aged-pack scenario (5× `R_int`), matching the
  real-trace test and demo — a healthy fitted pack barely sags, which is the
  physically honest outcome.
- **Dynamics-consistent whole-body control** (`jaxterity.wbc.solve_whole_body`).
  The kinematic `WBCSolver` answers "which qdd best satisfies the tasks"; the
  new solve answers the dynamic question — one QP over
  `[qdd, contact forces]` with the unactuated-row (floating-base) equations of
  motion `Su(M·qdd + h − ΣJcᵀλ) = 0` as a hard equality, unilateral
  contact-force bounds gated by each contact's schedule `active` gate (a swing
  foot transmits no force), and realizable actuator torques recovered by
  substitution. `inverse_dynamics` covers the fixed-base special case
  (qdd → tau for a manipulator), and `actuated_mask` derives the default
  actuation pattern (free-joint DOFs unactuated). Exercised on the real G1 in
  double support: the solved forces carry the robot's weight (Σfz ≈ m·g), the
  base rows of the equations of motion are satisfied, and a swing contact's
  force block is zero (`test/wbc/test_dynamics.py`). Named limitations: no
  friction cone (magnitude cap only) and soft task hierarchy only — both in
  `KNOWN_GAPS.md`. The stale "un-wired groundwork" framing on the contact
  scheduler and the fictitious `QPController` example in `SKILL.md` are
  replaced with the real `WBCSolver` / `solve_whole_body` API.
- **Reverse-mode autodiff through the MJX constraint solve** (`implicit_vjp=True`
  on `Robot.functional_dynamics` / `build_system` / `to_diagram`). MuJoCo's
  constraint solver is a data-dependent `lax.while_loop`, so `jax.grad` through
  `mjx.forward` raised and only forward-mode survived — at one pass per
  parameter. The new `jaxterity.robot.implicit` module wraps the solve with
  `jaxonomy.optimization.implicit_solver` (jaxonomy T-131): the forward pass
  runs MJX's solver untaped and byte-equivalent, and the backward pass solves
  the adjoint of the solver's own KKT condition, reconstructed from the
  constraint rows (equality, dof/tendon friction, and joint/tendon limits —
  contact rows are rejected at construction; the contact-complementarity
  residual is the tracked follow-up). One backward pass now yields gradients
  for *all* parameters and the state at once — verified against finite
  differences and forward mode on limit-active poses, RK4 rollouts, and
  `jaxonomy.simulate` (`test/gradients/test_implicit_vjp.py`). Pair with an
  explicit integrator (`rk4`): the `custom_vjp` forecloses forward-mode, which
  BDF's Newton loop needs even on the primal pass.
- **External-hardware validation of the DC-motor recipe (EMPS).** Added an
  opt-in `external_data` test (`test/sysid/external/`) that fits the
  `DCMotorWithFriction` recipe to the EMPS positioning-rig benchmark — real
  1 kHz lab data, ground truth outside the jax*y stack. It recovers the rig's
  mass and viscous/Coulomb friction to within 0.2% of the paper's own IDIM-LS
  identification and predicts a held-out validation trace (~13.6% RMS). The data
  is fetched on demand (`fetch_emps.py`, sha256-pinned), **not vendored**
  (unclear license), and the test skips unless present — excluded from
  `scripts/check.sh`/CI. Numbers recorded in `test/sysid/external/RESULTS.md`.
- **Independent-integrator validation for the `sysid.actuator` LM recipes.**
  The Servo / BLDC / SeriesElastic fitters were previously only checked against
  telemetry generated by the *same* fixed-step RK4 they use, so a shared
  discretization or sign error could pass silently. Added frozen reference
  traces produced by SciPy's implicit `Radau` integrator over a standalone
  transcription of each device ODE (`test/sysid/data/independent/`, regenerate
  with `generate.py`) and a recovery test
  (`test/sysid/test_actuator_recipe_independent.py`) that fits them through the
  recipe. There are additionally **cross-model** oracles (`generate_jaxonomy.py`)
  whose ground truth is jaxonomy physics, not a transcription of the device ODE:
  SEA from acausal Inertia/Spring/Damper, and BLDC from an acausal `IdealMotor`
  (current-loop P folded into an effective resistance so no feedback crosses the
  acausal boundary) — so a sign/coupling error in jaxterity's own SEA/BLDC
  equations is caught even if copied into the integrator transcription. The Servo
  gets an independent-*implementation* oracle (a jaxonomy causal block diagram on
  the BDF solver), a weaker level since its nonlinear feedback can't be a passive
  network. SciPy / jaxonomy are only needed to regenerate the traces, not to run
  the test.
  `KNOWN_GAPS.md` now also tracks the remaining sysid gaps explicitly (validation
  external to the stack, transmission backlash, the BLDC R/L/Ke electrical
  split).

## [1.0.1] - 2026-07-12

Packaging, dependency, and CI fixes; no public API changes.

- **`requires-python` is now `>=3.11`** (was `>=3.10`). `optimistix>=0.1`, a core
  dependency, requires Python 3.11+, so 1.0.0 was not actually installable on
  3.10 despite advertising it.
- **Support MuJoCo 3.10** and pin `mujoco>=3.10,<3.11`. 3.10 removed the legacy
  `mjData.qM` (a `mj_fullM` signature change) and switched the CG solver to
  Hager-Zhang, which shifts numerics; the inertia calls are updated and the
  goldens are validated on the 3.10 line.
- Free-fall zoo goldens are now compared through the numerical tolerance
  framework (`jaxterity.testing.tolerances`) rather than bit-exactly, so they are
  reproducible across CPU architectures (arm64 dev host / x86-64 CI).
- Correct the mypy configuration so type-checking passes across the CI matrix
  (it no longer pins an older target that rejected newer third-party stubs).
- CI is enabled and green (lint, types, tests on 3.11/3.12); the PR gate excludes
  the hardware/pi tests, matching `scripts/check.sh`.
- Fix the `self_maintenance_demo_so101` example to the current `ResidualMonitor`
  API; lint/format the tutorial notebooks.
- Bump the default `llm_eval` model id to `claude-sonnet-5`.

## [1.0.0] - 2026-07-11

First public release. The stable core — robot import, MJX-backed differentiable
dynamics, forward-mode system identification, the reference zoo, the attestation
handle, and the per-unit twin + self-check stack — is implemented, exercised in
CI, and backed by the evidence ledger ([`CLAIMS.md`](CLAIMS.md)). Some
subsystems are preview-stage (full whole-body control, the turnkey sysid-recipe
catalogue, complete actuator/sensor coverage); what is partial or not yet done
is tracked in [`KNOWN_GAPS.md`](KNOWN_GAPS.md).

## Robot model

- URDF and MJCF import → a `Robot` exposing an MJX-backed, differentiable
  Jaxonomy `Diagram` via `robot.to_diagram()`.
- Round-trip export to MJCF with calibrated parameters substituted.
- Identifiable inertial and joint parameters (`mass`, `com`, `inertia`,
  `damping`, `friction`, `armature`) threaded into the MJX model and fittable in
  place.
- Stable `attestation_handle`: a content hash over model structure + fitted
  parameters that the deployment compiler consumes as a provenance key.

## Simulation & autodiff

- Differentiable forward/inverse dynamics, forward kinematics, and contact via
  MJX.
- Forward-mode autodiff (`jax.jacfwd`) through MJX's joint-limit / contact
  constraint solver, where reverse-mode cannot trace the iterative solve.
- `jit`/`vmap`-safe robots and rollouts (batched trajectories, parallel reaches).

## System identification & calibration

- Forward-mode sysid: recover joint damping/friction and link inertials from
  telemetry via Levenberg–Marquardt on the differentiable rollout.
- Active sysid over a servo-bus abstraction (seeded loopback for tests; split
  capture → workstation fit for real hardware).
- Closed-loop sysid for geared servos: an inverse-dynamics equation-error fit
  (damping + Coulomb friction bound to the robot; measurement scale/offset
  reported), with a held-out split and cross-trajectory validation.
- Off-body calibration: per-servo thermal fit and battery Thévenin (`V_oc`,
  `R_int`) sag fit from telemetry.
- Every fit returns a `SysidResult` (fitted parameters, covariance, residuals,
  telemetry hash, recipe), applied with `.apply_to(robot)`.

## Actuator & sensor models

- Calibrated actuator blocks (DC motor with friction, servo, BLDC,
  harmonic-drive, series-elastic, cable/tendon) as Jaxonomy `LeafSystem`s, each
  with a `sysid_protocol` and a `validate(telemetry)` residual report.
- Sensor models: IMU, joint encoder (quantization + delay), six-axis
  force/torque (cross-axis coupling), magnetometer, and depth/lidar (simulation).

## Whole-body control & policies

- WBC primitives: a hierarchical QP with a task DSL (posture, end-effector,
  CoM, momentum, contact) and centroidal-dynamics helpers.
- A layered, agent-friendly "code-as-policies" API: raw torque/encoder access →
  mid-level task priorities and horizon shooting → reusable skills → high-level
  goals.
- Gym/Gymnax-compatible environment wrappers.
- A FastMCP server exposing the layered API and recipes as MCP tools.

## Per-unit digital twins & self-check

- Per-unit attested `Twin`: a calibrated robot + off-body physics (servo
  thermal, battery sag) + serial number, with its own attestation handle that is
  distinct per unit.
- A predictive self-check `CoProcessor` that rolls the twin forward beside a
  controller, holding rate with explicit deadline accounting.
- A `SafetyMonitor` returning Ok / Derate / Veto against an operator-declared
  envelope (servo-thermal ceiling, bus-voltage floor, torque/joint margins),
  naming the binding constraint and the analytic time-to-breach.
- `preflight`: accept or reject a candidate policy against a unit's twin,
  binding the verdict to the twin's attestation handle.
- A reduced NumPy co-processor (thermal + battery forecast) that runs on a
  Raspberry Pi at rate, faithful to the JAX physics models.
- Self-maintenance helpers: windowed re-fit tracking parameter drift in a linked
  attestation chain, residual fault surfacing, and a capability envelope that
  shrinks as a unit heats.

## Reference robot zoo

- Ready-to-run robots with import and dynamics goldens: Cartpole, the SO-100 /
  SO-101 arm (with a real closed-loop calibration from hardware telemetry),
  Crazyflie, and the Unitree G1.
- `zoo.load`, `zoo.calibrated`, and `zoo.recalibrate`.

## Diagnostics & visualization

- `parity_report` quantifying sim-vs-real divergence and pointing at the
  most-likely-mismatched parameters.
- A Rerun adapter streaming 3D link transforms and per-joint signals.
- Post-hoc MuJoCo rendering of mesh-free zoo trajectories through full-mesh
  models, with GIF/MP4 helpers.

## Integrations & tooling

- LeRobot interoperability: write and read datasets in the `LeRobotDataset`
  format.
- CLI entry points (`jaxterity calibrate`, `simulate`, `export`).
- Worked, executed example notebooks and scripts, one per zoo robot.
