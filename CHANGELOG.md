# Changelog

All notable changes to hydr will be documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
hydr uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Breaking

- `NodeInflowSpec` has a new `baseline_pattern` field. Set it to `None` to keep a constant baseline.

### Added

- `InflowPattern` scales a node's baseline inflow by month, day of the week and hour of the day.
- `parse_swmm_inp` reads dry weather flows from `[DWF]` and time patterns from `[PATTERNS]`, which it skipped.

### Changed

- `parse_swmm_inp` returns an error for pumps, outlets, more than one barrel, and storage whose area varies with depth, where it left them out or read them as something else.
- `parse_swmm_inp` returns an error for storage with a surcharge depth or seepage, which it left out.
- `parse_swmm_inp` uses ponded areas only with `ALLOW_PONDING YES`, as SWMM does. Add that option to keep ponding.

### Fixed

- `NativePipeNetwork` keeps the water balance when a junction starts or stops ponding, where it created or lost water at the rim.
- `NativePipeNetwork` scales a partly closed conduit's flow by its setting once, where it scaled it on every substep and almost stopped the flow.
- `NativePipeNetwork` floods a storage node that is full, where its water level rose without limit.
- `UnconfinedAquifer` no longer creates water where the aquifer bottom is steep and a cell drains empty.
- `RiverAquiferCoupler` shares a cell's water equally between its river links, where a later link received less.
- `parse_swmm_inp` reads `LINK_OFFSETS ELEVATION` and `*` offsets, where it took elevations as depths.
- `parse_swmm_inp` reads dated time series that run over several days and counts them from `START_DATE` and `START_TIME`.
- `parse_swmm_inp` applies `MIN_SURFAREA` to junctions listed before it.

## [0.5.1] - 2026-12-10

### Added

- `sewer`: Gravity sewer and sanitary designs get steady-state checks for capacity, normal depth, backwater levels, cover, velocity, tractive shear, and backdrop manholes against EN 752, Ten States, or MSIG Vol. 3 limits, plus pumping station and rising main sizing. Use `hydr::drainage::sewer`.

## [0.5.0] - 2026-12-07

### Breaking

- `numr`, `solvr`: Upgrades `numr` to `1.1` and `solvr` to `0.6.1`. Update downstream dependencies to `numr 1.1` and `solvr 0.6.1`.

### Added

- `hydr-drainage`: add pure-Rust `RectangularOpen` and `Trapezoidal` open-channel cross-sections, transverse broad-crested weirs with Villemonte submergence (`WeirSpec`), circular/rectangular orifices with continuous weir-to-orifice transition (`OrificeSpec`), time-varying node inflow hydrographs (`InflowSeries`, `NodeInflowSpec`), and a pure-Rust SI `.inp` network parser/runner (`parse_swmm_inp`, `NativePipeNetwork::from_inp_str`).

## [0.4.0] - 2026-12-04

### Breaking

- `numr`, `solvr`: Upgrades `numr` to `1.0` and `solvr` to `0.6`. Update downstream dependencies to `numr 1.0` and `solvr 0.6`.

### Added

- `hydr::channel`: Adds trapezoidal open-channel geometry (`ChannelGeometry::Trapezoidal`, `TrapezoidalChannelCell`) supporting `Wall`, `Exterior`, and vertical-bank `FluxPort` endpoints and lateral bank-link coupling. Construct reaches with `ChannelReach::new`.
- `hydr::solver`: Adds subgrid terrain storage-elevation, wet-fraction, and face-conveyance tables (`SubgridTerrain`, `SubgridCellCurve`, `SubgridFaceCurve`) with optional incised sub-pixel channels for coarse 2D grids. Attach tables via `Solver::with_subgrid_terrain`.
- `hydr::solver`: Adds opt-in D8-routed 2D subsurface baseflow exfiltration (`BaseflowConfig`, `SubsurfaceBaseflow`). Attach baseflow via `Solver::with_baseflow`.
- `hydr::solver`: Adds opt-in 2D unconfined Darcy groundwater (`GroundwaterConfig`, `RootZoneConfig`, `UnconfinedAquifer`) with optional root-zone ET and independent subsurface spin-up (`UnconfinedAquifer::spin_up`). Attach groundwater via `Solver::with_groundwater` or call `spin_up` on `UnconfinedAquifer` before surface-groundwater coupling.
- `hydr::coupling`: Adds conservative bidirectional exchange between river reaches and unconfined aquifers via `RiverAquiferCoupler`. Construct a coupler with `RiverAquiferCoupler::new`.

### Fixed

- `hydr::coupling`: Zeros sub-nanolitre grazing weir exchange volumes before transfer aggregation. No action required.

## [0.3.1] - 2026-11-26

### Fixed

- `hydr::solver`: Handles the exact analytical infinite-friction limit (`qx = qy = 0`) when vanishing depth (`h -> 0`) causes `h^(7/3)` underflow or Manning drag overflow on steep draining slopes, instead of aborting with a nonfinite denominator error.

## [0.3.0] - 2026-11-25

### Breaking

- `numr`, `solvr`: Requires `numr 0.17.0` and `solvr 0.5.0`. Update callers to the same tensor and solver crate versions.

### Added

- `hydr::solver`: Adds native-async `WgpuRuntime` methods (`advance_to_async`, `advance_controlled_async`, `depth_m_async`, `state_async`, `cumulative_infiltration_m_async`, `snapshot_data_async`) on `SurfaceSolverF32<WgpuRuntime>` for browser `wasm32` WebGPU execution without synchronous readback deadlocks. Use them on `wasm32` after initializing `WgpuClient::new_async`.
- `hydr::solver`: Adds per-face exterior open boundary masks (`SurfaceF32OpenMasks`, `SurfaceSolverF32::with_open_masks`, `set_open_masks`) across CPU, CUDA, and WebGPU. Attach masks to keep closed exterior faces reflecting while opening selected outflow faces.

## [0.2.0] - 2026-11-24

### Added

- `hydr::coupling`: Adds simultaneous 3-way coordinator `SurfaceChannelDrainageBatch` coupling 2D surface flow, 1D river channels (plus level pools, structures, controls, and runoff via `SurfaceChannelBatch`), and pinned EPA SWMM v5.2.4 piped drainage over a single common step with midpoint-head iteration, bit-identical SWMM rollback, and atomic 3-way checkpoints. Construct via `SurfaceChannelDrainageBatch::new`.
- `hydr::drainage`: Adds pure-Rust (`#![forbid(unsafe_code)]`, zero external binary dependency) 1D dynamic-wave Preissmann-slot pressurized-pipe solver `NativePipeNetwork` supporting circular and box conduits, free-surface to pressurized surcharge transitions, link control actuation, transactional rollback, and portable checkpoints. Construct via `NativePipeNetwork::new`.
- `hydr::solver`: Upgrades `SurfaceSolverF32` (CPU, CUDA, and WebGPU) with per-side open exterior boundaries (`SurfaceF32Boundaries`: `Wall`, `Transmissive`, `Stage`, `Discharge`), vectorized `DType::F32` Modified Green-Ampt infiltration (`SurfaceF32Soil`), opt-in 2nd-order well-balanced MUSCL reconstruction (`SurfaceF32SpatialOrder::SecondOrderMuscl`), and coastal wind/Coriolis/pressure forcing (`SurfaceF32CoastalForcing`).
- `hydr::solver`: Adds `SubgridTerrain` and `SubgridCellCurve` for exact fine-DEM subgrid storage-elevation and wet-fraction tables on coarse 2D grids.
- `hydr::solver`: Adds opt-in `CoastalForcing` (wind stress, atmospheric pressure gradient, and energy-preserving Crank-Nicolson Coriolis rotation) to certified `F64` `Solver<R>` via `Solver::with_coastal_forcing` and `Solver::set_coastal_forcing`.

## [0.1.0] - 2026-11-24

Initial public release of `hydr` on `numr 0.16` and `solvr 0.4`.

### Added

- `hydr::solver`: Adds 2D shallow-water finite-volume solver (`Solver`, certified `F64`) with hydrostatic bed reconstruction, HLL fluxes, Manning friction, five physical open boundary kinds, forecast splicing, and complete checkpoints, plus opt-in `SurfaceSolverF32` running natively in `F32` on CPU, CUDA, and WebGPU (`WgpuRuntime`). Call `Solver::new` for certified `F64` or `SurfaceSolverF32::new` for fast `F32`/WebGPU.
- `hydr::soil`, `hydr::runoff`: Adds Modified Green-Ampt infiltration, nonlinear reservoir routing, three-subarea subcatchments, and explicit rainfall ownership plans. Attach soil through `SolverSetup` and runoff through `RunoffPoolBatch` or `SurfaceChannelBatch`.
- `hydr::channel`: Adds 1D rectangular, triangular, and certified surveyed reaches with six endpoint policies, lateral momentum sources, and section epoch schedules. Construct reaches with `ChannelReach::new`.
- `hydr::storage`, `hydr::structures`: Adds closed level pools, weir/orifice/gate/pump/HDS-5 culvert laws with blockage, sediment, and closure conditions, sampled operating controls, gate actuators, and prescribed geometry schedules.
- `hydr::drainage`: Adds safe Rust wrapper (`#![forbid(unsafe_code)]`) over the pinned EPA SWMM v5.2.4 piped drainage worker with canonical SI conversion, EXTRAN/SLOT surcharge checks, live external link actuation, transactional rollback, and signed checkpoints. Build the worker with `tools/reference/swmm_drainage_build.py`.
- `hydr::coupling`: Adds conservative coordinators (`CoupledLevelPoolBatch`, `ChannelPoolBatch`, `RunoffPoolBatch`, `SurfaceChannelBatch`, `SurfaceDrainageBatch`) with exclusive parameter/control authority tables, certified crossing localization, and atomic dual-component checkpoints.
- `hydr::capability`: Adds stable component capability declarations (`<component>_capabilities()`) backed by admission and runtime evidence tests.
