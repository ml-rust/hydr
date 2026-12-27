//! Pure-Rust 1D dynamic-wave pressurized-pipe, open-channel, and control-structure drainage solver.
//!
//! Runs with `#![forbid(unsafe_code)]` and zero external binary dependencies, supporting
//! free-surface gravity flow, smooth pressurized surcharge transitions via the Preissmann slot,
//! open rectangular and trapezoidal channels, weirs with Villemonte submergence, circular and
//! rectangular orifices with smooth weir-flow transition, time-varying lateral inflow hydrographs,
//! pure-Rust `.inp` parsing, exact SI continuity accounting, transactional rollback, and portable
//! checkpoints.

mod capabilities;
mod engine;
mod geometry;
mod inp_parser;
mod network;
mod structures;

pub use capabilities::native_pipe_drainage_capabilities;
pub use engine::{NativeDrainageModel, NativePipeNetwork, NativePipeTrial};
pub use geometry::{ConduitHydraulics, PipeCrossSection};
pub use inp_parser::parse_swmm_inp;
pub use network::{
    NATIVE_PIPE_CONTRACT_VERSION, NATIVE_PIPE_SNAPSHOT_SCHEMA, NativePipeConduitState,
    NativePipeConfig, NativePipeLedger, NativePipeNetworkSpec, NativePipeNodeState,
    NativePipeOrificeState, NativePipeSnapshotData, NativePipeState, NativePipeWeirState,
    PipeConduitSpec, PipeNodeKind, PipeNodeSpec, PipeOutfallBoundary,
};
pub use structures::{
    InflowPattern, InflowSeries, NodeInflowSpec, OrificeHydraulics, OrificeKind, OrificeShape,
    OrificeSpec, WeirHydraulics, WeirKind, WeirSpec, evaluate_orifice_flow, evaluate_weir_flow,
};
