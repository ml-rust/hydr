//! Channel flow through a caller-selected numerical runtime.

mod accounting;
mod admission;
mod boundary;
mod boundary_config;
mod boundary_trace;
mod capabilities;
mod cfl_front_states;
mod cfl_fronts;
mod cfl_speeds;
mod config;
mod conserved_point;
mod conserved_update;
mod context;
pub(crate) mod coupling;
pub(crate) mod coupling_end_state;
pub(crate) mod coupling_reservation;
mod coupling_reserved;
mod coupling_rest_wall;
mod definition;
mod engine;
mod error;
mod flux;
mod flux_port;
mod forcing;
mod friction;
mod geometry;
mod interval;
mod interval_start;
mod output;
mod receipt;
mod reconstruction;
mod riemann_diagnostics;
mod rounding;
#[path = "../geometry/mod.rs"]
mod section_epochs;
mod segmented_max;
mod snapshot;
mod sources;
mod speed_memo;
mod stepping;
mod surveyed_boundary;
mod surveyed_recovery;
mod surveyed_residuals;
mod surveyed_transport;
mod surveyed_update;
mod transport;
mod trapezoidal;
mod triangle_reconstruction;
mod triangular;

pub use boundary_config::ChannelBoundaryConfig;
pub use boundary_trace::{ChannelBoundaryTrace, ChannelReservoirTrace};
pub use capabilities::{
    rectangular_reach_capabilities, surveyed_reach_capabilities, triangular_reach_capabilities,
};
pub use config::{ChannelConfig, ChannelTriangularReconstruction};
pub use definition::{
    ChannelBoundary, ChannelEnd, ChannelForcingInterval, ChannelGeometry, ChannelInitialState,
    ChannelLateralBinding, ChannelLateralDirection, ChannelLateralInput, ChannelReachDefinition,
    RectangularChannelCell, TrapezoidalChannelCell, TriangularChannelCell,
};
pub use engine::{ChannelReach, ChannelStep};
pub use error::ChannelError;
pub use flux_port::ChannelFluxPort;
pub use geometry::{ChannelSurveyedConfig, SurveyedChannelCell};
pub use output::{
    ChannelCellResult, ChannelFrictionGeometryDiagnostics, ChannelLateralLedger,
    ChannelLateralReceipt, ChannelLateralStateData, ChannelRiemannDiagnostics,
    ChannelStepDiagnostics, ChannelWaterLedger,
};
pub use section_epochs::{
    ChannelSectionEpoch, ChannelSectionSchedule, active_channel_section_epochs, active_geometry_at,
    check_channel_section_schedules, geometry_digest_bits, next_channel_section_event_after,
};
pub use snapshot::{
    CHANNEL_CONTRACT_VERSION, CHANNEL_SNAPSHOT_SCHEMA, ChannelIntervalSnapshotData,
    ChannelSnapshot, ChannelSnapshotData,
};

pub use forcing::{
    ChannelTensorBoundary, ChannelTensorFluxPort, ChannelTensorForcingInterval,
    ChannelTensorLateralInput, ChannelTensorWaterAmount,
};

pub(crate) mod surveyed;
pub(crate) mod surveyed_points;
pub use surveyed::{
    PrismaticRiemannConfig, PrismaticRiemannError, PrismaticRiemannRejection,
    PrismaticRiemannResult, PrismaticRiemannWork,
};
pub use surveyed_points::{PrismaticPointRiemannResult, PrismaticPointTraceKind};
