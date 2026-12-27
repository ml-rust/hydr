//! Pinned EPA SWMM v5.2.4 piped drainage network solver.
//!
//! Exposes canonical SI state (`m`, `m³`, `m³/s`, `s`), transactional step rollback,
//! complete hidden-state snapshots, and explicit surcharge-method and control-authority
//! declarations.
//!
//! [`sewer`] holds steady-state gravity sewer, sanitary design code, and pumping station checks.

mod capabilities;
mod definition;
mod engine;
mod error;
pub mod native;
mod protocol;
pub mod sewer;
mod state;

pub use capabilities::swmm_drainage_capabilities;
pub use definition::{SwmmControlAuthority, SwmmDrainageDefinition, SwmmSurchargeMethod};
pub use engine::{SwmmDrainage, SwmmDrainageTrial};
pub use error::DrainageError;
pub use native::{
    ConduitHydraulics, InflowPattern, InflowSeries, NATIVE_PIPE_CONTRACT_VERSION,
    NATIVE_PIPE_SNAPSHOT_SCHEMA, NativeDrainageModel, NativePipeConduitState, NativePipeConfig,
    NativePipeLedger, NativePipeNetwork, NativePipeNetworkSpec, NativePipeNodeState,
    NativePipeOrificeState, NativePipeSnapshotData, NativePipeState, NativePipeTrial,
    NativePipeWeirState, NodeInflowSpec, OrificeHydraulics, OrificeKind, OrificeShape, OrificeSpec,
    PipeConduitSpec, PipeCrossSection, PipeNodeKind, PipeNodeSpec, PipeOutfallBoundary,
    WeirHydraulics, WeirKind, WeirSpec, evaluate_orifice_flow, evaluate_weir_flow,
    native_pipe_drainage_capabilities, parse_swmm_inp,
};
pub use state::{
    FT_TO_M, FT3_TO_M3, SWMM_DRAINAGE_CONTRACT_VERSION, SWMM_DRAINAGE_SNAPSHOT_SCHEMA,
    SwmmContinuityLedger, SwmmDrainageSnapshotData, SwmmDrainageState, SwmmInpUnitSystem,
    SwmmLinkCommand, SwmmLinkState, SwmmNetworkSummary, SwmmNodeState,
};
