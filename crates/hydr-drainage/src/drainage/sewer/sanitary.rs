//! Sanitary sewer network inputs, violations, schedule rows, and report.

use std::collections::HashMap;

use super::design_code::SewerPipeMaterial;
use super::error::SewerError;
use super::gravity::{GravityPipe, Manhole, manhole_index, validate_network};

/// Local sanitary inflow entering a [`Manhole`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ManholeInflow {
    /// Receiving [`Manhole::id`].
    pub manhole_id: String,
    /// Local tributary population equivalent (`PE`, `>= 0`).
    pub population_equivalent: f64,
    /// Direct point discharge, e.g. industrial or pumped inflow (`L/s`, `>= 0`).
    pub point_flow_l_s: f64,
}

/// Gravity sanitary sewer pipe connecting two [`Manhole`] structures.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SewerPipe {
    /// Unique pipe identifier (e.g. `"S-1"`).
    pub id: String,
    /// Upstream [`Manhole::id`].
    pub from_manhole: String,
    /// Downstream [`Manhole::id`].
    pub to_manhole: String,
    /// Internal pipe diameter (`m`, `> 0`).
    pub diameter_m: f64,
    /// Pipe material supplying Manning `n`.
    pub material: SewerPipeMaterial,
    /// Pipe invert elevation at the upstream manhole (`m`).
    pub upstream_invert_m: f64,
    /// Pipe invert elevation at the downstream manhole (`m`).
    pub downstream_invert_m: f64,
}

/// Sanitary design rule violation detected on a [`SewerPipe`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "kind", rename_all = "snake_case"))]
pub enum SewerViolationKind {
    /// Diameter is below the code's `min_public_diameter_m`.
    MinDiameter {
        /// Pipe internal diameter (`m`).
        actual_m: f64,
        /// Minimum public sewer diameter (`m`).
        min_m: f64,
    },
    /// Normal depth ratio `d/D` exceeds the code's `max_depth_ratio_d_over_d`.
    MaxDepthRatio {
        /// Computed depth ratio (dimensionless).
        actual_ratio: f64,
        /// Maximum depth ratio (dimensionless).
        max_ratio: f64,
    },
    /// Velocity falls below the code's `min_velocity_ms`.
    MinVelocity {
        /// Computed velocity (`m/s`).
        actual_ms: f64,
        /// Minimum self-cleansing velocity (`m/s`).
        min_ms: f64,
    },
    /// Velocity exceeds the code's `max_velocity_ms`.
    MaxVelocity {
        /// Computed velocity (`m/s`).
        actual_ms: f64,
        /// Maximum non-scouring velocity (`m/s`).
        max_ms: f64,
    },
    /// Tractive shear `τ = ρ g R S` falls below the code's `min_tractive_shear_pa`.
    MinTractiveShear {
        /// Computed tractive shear (`Pa`).
        actual_pa: f64,
        /// Minimum tractive shear (`Pa`).
        min_pa: f64,
    },
    /// Crown cover falls below the code's `min_cover_m`.
    MinCover {
        /// Smaller of the two end covers (`m`).
        actual_m: f64,
        /// Minimum cover (`m`).
        min_m: f64,
    },
    /// Crown cover exceeds the code's `max_cover_m`.
    MaxCover {
        /// Larger of the two end covers (`m`).
        actual_m: f64,
        /// Maximum cover (`m`).
        max_m: f64,
    },
    /// Pipe plan length exceeds the code's `max_manhole_spacing_m`.
    MaxManholeSpacing {
        /// Horizontal pipe length (`m`).
        actual_m: f64,
        /// Maximum manhole spacing (`m`).
        max_m: f64,
    },
    /// Slope is zero or adverse (`upstream_invert_m <= downstream_invert_m`).
    AdverseSlope {
        /// Longitudinal slope (`m/m`).
        actual_slope: f64,
    },
    /// Peak wet weather flow exceeds the full-bore Manning capacity.
    CapacityExceeded {
        /// Peak wet weather flow (`m³/s`).
        pwwf_m3s: f64,
        /// Full-bore Manning capacity (`m³/s`).
        full_capacity_m3s: f64,
    },
    /// Hydraulic grade line rises above a manhole rim (surface flooding).
    Surcharged {
        /// Hydraulic grade line elevation (`m`).
        hgl_m: f64,
        /// Manhole rim elevation (`m`).
        rim_elevation_m: f64,
    },
}

/// Violation record binding a [`SewerViolationKind`] to a [`SewerPipe::id`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SewerViolation {
    /// Identifier of the violating pipe.
    pub pipe_id: String,
    /// Violation details.
    pub kind: SewerViolationKind,
}

/// Manhole schedule row of a [`SewerNetworkReport`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ManholeScheduleRow {
    /// Manhole identifier.
    pub manhole_id: String,
    /// Plan Easting coordinate (`m`).
    pub x: f64,
    /// Plan Northing coordinate (`m`).
    pub y: f64,
    /// Rim elevation (`m`).
    pub rim_elevation_m: f64,
    /// Sump or floor invert elevation (`m`).
    pub invert_elevation_m: f64,
    /// Manhole depth `rim_elevation_m - invert_elevation_m` (`m`).
    pub depth_m: f64,
    /// Internal chamber diameter (`m`).
    pub diameter_m: f64,
    /// Local tributary population equivalent entering here (`PE`).
    pub local_pe: f64,
    /// Cumulative population equivalent through this manhole (`PE`).
    pub cumulative_pe: f64,
    /// Local direct point flow entering here (`L/s`).
    pub local_point_flow_l_s: f64,
    /// Governing hydraulic grade line elevation (`m`).
    pub hgl_m: f64,
    /// Largest drop from an incoming pipe invert to the outlet invert (`m`).
    pub max_incoming_drop_m: f64,
    /// `true` when `max_incoming_drop_m` reaches the code's backdrop threshold.
    pub requires_backdrop: bool,
}

/// Pipe schedule row of a [`SewerNetworkReport`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SewerPipeScheduleRow {
    /// Pipe identifier.
    pub pipe_id: String,
    /// Upstream [`Manhole::id`].
    pub from_manhole: String,
    /// Downstream [`Manhole::id`].
    pub to_manhole: String,
    /// Pipe material.
    pub material: SewerPipeMaterial,
    /// Internal diameter (`m`).
    pub diameter_m: f64,
    /// Horizontal centre-to-centre length (`m`).
    pub length_m: f64,
    /// Upstream invert elevation (`m`).
    pub upstream_invert_m: f64,
    /// Downstream invert elevation (`m`).
    pub downstream_invert_m: f64,
    /// Longitudinal slope (`m/m`).
    pub slope: f64,
    /// Inverse slope `X` of `1:X`, or `None` for a slope at or below `1e-12`.
    pub slope_one_in: Option<f64>,
    /// Cumulative upstream population equivalent carried (`PE`).
    pub cumulative_pe: f64,
    /// Cumulative upstream sewer length including this pipe (`m`).
    pub cumulative_length_m: f64,
    /// Average dry weather flow (`m³/s`).
    pub adwf_m3s: f64,
    /// Peak flow factor (dimensionless).
    pub peak_factor: f64,
    /// Peak dry weather flow `ADWF × peak_factor` (`m³/s`).
    pub pdwf_m3s: f64,
    /// Cumulative groundwater infiltration (`m³/s`).
    pub infiltration_m3s: f64,
    /// Cumulative direct point discharge (`m³/s`).
    pub point_flow_m3s: f64,
    /// Peak wet weather design flow `PDWF + infiltration + point flow` (`m³/s`).
    pub pwwf_m3s: f64,
    /// Full-bore Manning capacity (`m³/s`).
    pub full_capacity_m3s: f64,
    /// Full-bore Manning velocity (`m/s`).
    pub full_velocity_ms: f64,
    /// Normal depth at `pwwf_m3s` (`m`).
    pub flow_depth_m: f64,
    /// Normal depth ratio `d/D` (dimensionless).
    pub depth_ratio_d_over_d: f64,
    /// Velocity at `pwwf_m3s` (`m/s`).
    pub velocity_ms: f64,
    /// Hydraulic radius `R = A / P` at the normal depth (`m`).
    pub hydraulic_radius_m: f64,
    /// Boundary tractive shear `τ = ρ g R S` (`Pa`).
    pub tractive_shear_pa: f64,
    /// Crown cover at the upstream manhole (`m`).
    pub upstream_cover_m: f64,
    /// Crown cover at the downstream manhole (`m`).
    pub downstream_cover_m: f64,
    /// Upstream hydraulic grade line elevation (`m`).
    pub upstream_hgl_m: f64,
    /// Downstream hydraulic grade line elevation (`m`).
    pub downstream_hgl_m: f64,
    /// Upstream energy grade line elevation (`m`).
    pub upstream_egl_m: f64,
    /// Downstream energy grade line elevation (`m`).
    pub downstream_egl_m: f64,
}

/// Sanitary sewer analysis report with schedules and rule diagnostics.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SewerNetworkReport {
    /// Name of the design code used.
    pub code_name: String,
    /// Manhole schedule, in input order.
    pub manhole_schedule: Vec<ManholeScheduleRow>,
    /// Pipe schedule, in input order.
    pub pipe_schedule: Vec<SewerPipeScheduleRow>,
    /// Rule violations, grouped by pipe in input order.
    pub violations: Vec<SewerViolation>,
    /// Identifiers of manholes that require a backdrop, in input order.
    pub backdrop_manholes: Vec<String>,
    /// Total sewer length (`m`).
    pub total_length_m: f64,
    /// Total population equivalent entering the network (`PE`).
    pub total_pe: f64,
    /// Total peak wet weather flow reaching outfall manholes (`m³/s`).
    pub outfall_pwwf_m3s: f64,
    /// `true` when `violations` is empty.
    pub passes_all_checks: bool,
}

/// Directed acyclic sanitary sewer network of [`Manhole`] nodes, [`SewerPipe`] conduits, and
/// [`ManholeInflow`] loads.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SewerNetwork {
    /// Manholes and outfall structures.
    pub manholes: Vec<Manhole>,
    /// Gravity sanitary sewer pipes.
    pub pipes: Vec<SewerPipe>,
    /// Local population equivalent and point flow loads.
    pub inflows: Vec<ManholeInflow>,
}

impl SewerNetwork {
    /// Builds a validated network.
    ///
    /// Checks pipe materials, the gravity network rules of [`PipeNetwork::new`], and that every
    /// inflow references a known manhole with finite non-negative loads.
    ///
    /// [`PipeNetwork::new`]: super::PipeNetwork::new
    pub fn new(
        manholes: Vec<Manhole>,
        pipes: Vec<SewerPipe>,
        inflows: Vec<ManholeInflow>,
    ) -> Result<Self, SewerError> {
        let network = Self {
            manholes,
            pipes,
            inflows,
        };
        network.validate_structure()?;
        network.local_loads(&manhole_index(&network.manholes))?;
        Ok(network)
    }

    /// Validates pipe materials and the gravity network formed with zero flows.
    pub(super) fn validate_structure(&self) -> Result<(), SewerError> {
        for pipe in &self.pipes {
            pipe.material.validate()?;
        }
        validate_network(&self.manholes, &self.gravity_pipes(None))
    }

    /// Gravity pipes carrying `flows_m3s`, or zero flow when `None`.
    pub(super) fn gravity_pipes(&self, flows_m3s: Option<&[f64]>) -> Vec<GravityPipe> {
        self.pipes
            .iter()
            .enumerate()
            .map(|(idx, pipe)| GravityPipe {
                id: pipe.id.clone(),
                from_manhole: pipe.from_manhole.clone(),
                to_manhole: pipe.to_manhole.clone(),
                diameter_m: pipe.diameter_m,
                manning_n: pipe.material.manning_n(),
                upstream_invert_m: pipe.upstream_invert_m,
                downstream_invert_m: pipe.downstream_invert_m,
                design_flow_m3s: flows_m3s.and_then(|f| f.get(idx).copied()).unwrap_or(0.0),
            })
            .collect()
    }

    /// Sums validated local population equivalent and point flow (`L/s`) per manhole.
    pub(super) fn local_loads(
        &self,
        index: &HashMap<&str, usize>,
    ) -> Result<(Vec<f64>, Vec<f64>), SewerError> {
        let mut local_pe = vec![0.0_f64; self.manholes.len()];
        let mut local_point_l_s = vec![0.0_f64; self.manholes.len()];
        for inflow in &self.inflows {
            let id = &inflow.manhole_id;
            if !inflow.population_equivalent.is_finite() || inflow.population_equivalent < 0.0 {
                return Err(SewerError::InvalidInflow(format!(
                    "inflow at manhole `{id}` has invalid population_equivalent {}",
                    inflow.population_equivalent
                )));
            }
            if !inflow.point_flow_l_s.is_finite() || inflow.point_flow_l_s < 0.0 {
                return Err(SewerError::InvalidInflow(format!(
                    "inflow at manhole `{id}` has invalid point_flow_l_s {}",
                    inflow.point_flow_l_s
                )));
            }
            let idx = index.get(id.as_str()).copied().ok_or_else(|| {
                SewerError::InvalidInflow(format!("inflow references unknown manhole `{id}`"))
            })?;
            local_pe[idx] += inflow.population_equivalent;
            local_point_l_s[idx] += inflow.point_flow_l_s;
        }
        Ok((local_pe, local_point_l_s))
    }
}
