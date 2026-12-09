//! Steady-state gravity sewer and pumping station design checks.
//!
//! [`PipeNetwork`] checks circular gravity pipes with Manning full-bore capacity, partially-full
//! normal depth, a backwater HGL/EGL march from the outfalls, and cover, slope, velocity,
//! capacity, and surcharge rules. [`SewerNetwork`] routes sanitary population equivalent,
//! infiltration, and point flows through the same hydraulics and checks a [`SewerDesignCode`],
//! including tractive shear and backdrop manholes. [`analyze_pumping_station`] sizes a wet well
//! and Hazen-Williams rising main. All quantities are SI (`m`, `m³/s`, `m/s`, `Pa`, `kW`).

mod backwater;
mod constants;
mod design_code;
mod error;
mod geometry;
mod gravity;
mod pumping;
mod sanitary;
mod sanitary_analysis;

pub use constants::{MAX_NORMAL_DEPTH_RATIO, STANDARD_GRAVITY_M_PER_S2, WATER_DENSITY_KG_PER_M3};
pub use design_code::{PeakFlowFormula, SewerDesignCode, SewerFlowConfig, SewerPipeMaterial};
pub use error::SewerError;
pub use gravity::{
    GravityPipe, Manhole, PipeCheckRule, PipeHydraulicResult, PipeNetwork, PipeNetworkReport,
    PipeViolation, PipeViolationKind,
};
pub use pumping::{
    PumpingStationReport, PumpingStationSpec, PumpingStationViolation, analyze_pumping_station,
};
pub use sanitary::{
    ManholeInflow, ManholeScheduleRow, SewerNetwork, SewerNetworkReport, SewerPipe,
    SewerPipeScheduleRow, SewerViolation, SewerViolationKind,
};
