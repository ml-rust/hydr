//! Gravity pipe network inputs, check rules, results, and topology validation.

use std::collections::{HashMap, VecDeque};

use super::error::SewerError;

/// Junction structure (manhole, catch basin, or outfall) in a [`PipeNetwork`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Manhole {
    /// Unique structure identifier (e.g. `"MH-1"`).
    pub id: String,
    /// Plan Easting coordinate (`m`).
    pub x: f64,
    /// Plan Northing coordinate (`m`).
    pub y: f64,
    /// Finished ground or cover rim elevation (`m`).
    pub rim_elevation_m: f64,
    /// Structure sump or floor invert elevation (`m`).
    pub invert_elevation_m: f64,
    /// Internal chamber diameter (`m`, `> 0`).
    pub diameter_m: f64,
}

/// Gravity circular conduit connecting two [`Manhole`] structures.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GravityPipe {
    /// Unique pipe identifier (e.g. `"P-1"`).
    pub id: String,
    /// Upstream [`Manhole::id`].
    pub from_manhole: String,
    /// Downstream [`Manhole::id`].
    pub to_manhole: String,
    /// Internal pipe diameter (`m`, `> 0`).
    pub diameter_m: f64,
    /// Manning roughness coefficient `n` (`s/m^(1/3)`, `> 0`, e.g. `0.013` for concrete).
    pub manning_n: f64,
    /// Pipe invert elevation at the upstream manhole (`m`).
    pub upstream_invert_m: f64,
    /// Pipe invert elevation at the downstream manhole (`m`).
    pub downstream_invert_m: f64,
    /// Peak design discharge carried by this pipe (`m³/s`, `>= 0`).
    pub design_flow_m3s: f64,
}

/// Design compliance rules checked against every pipe in a [`PipeNetwork`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PipeCheckRule {
    /// Minimum soil cover above the pipe crown (`m`). Default: `0.9`.
    pub min_cover_m: f64,
    /// Maximum soil cover above the pipe crown (`m`). Default: `6.0`.
    pub max_cover_m: f64,
    /// Minimum longitudinal slope (`m/m`). Default: `0.005`.
    pub min_slope: f64,
    /// Maximum longitudinal slope (`m/m`). Default: `0.15`.
    pub max_slope: f64,
    /// Minimum self-cleansing velocity (`m/s`). Default: `0.6`.
    pub min_velocity_ms: f64,
    /// Maximum non-scouring velocity (`m/s`). Default: `3.0`.
    pub max_velocity_ms: f64,
}

impl Default for PipeCheckRule {
    fn default() -> Self {
        Self {
            min_cover_m: 0.9,
            max_cover_m: 6.0,
            min_slope: 0.005,
            max_slope: 0.15,
            min_velocity_ms: 0.6,
            max_velocity_ms: 3.0,
        }
    }
}

impl PipeCheckRule {
    /// Validates that all bounds are finite, non-negative, and ordered.
    pub fn validate(&self) -> Result<(), SewerError> {
        let ordered =
            |min: f64, max: f64| min.is_finite() && max.is_finite() && min >= 0.0 && max >= min;
        if !ordered(self.min_cover_m, self.max_cover_m)
            || !ordered(self.min_slope, self.max_slope)
            || !ordered(self.min_velocity_ms, self.max_velocity_ms)
        {
            return Err(SewerError::InvalidRules(format!(
                "pipe check rule bounds must be finite with 0 <= min <= max, got {self:?}"
            )));
        }
        Ok(())
    }
}

/// Design or hydraulic rule violation detected on a [`GravityPipe`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "kind", rename_all = "snake_case"))]
pub enum PipeViolationKind {
    /// Crown cover falls below [`PipeCheckRule::min_cover_m`].
    MinCover {
        /// Smaller of the two end covers (`m`).
        actual_m: f64,
        /// Required minimum cover (`m`).
        min_m: f64,
    },
    /// Crown cover exceeds [`PipeCheckRule::max_cover_m`].
    MaxCover {
        /// Larger of the two end covers (`m`).
        actual_m: f64,
        /// Allowed maximum cover (`m`).
        max_m: f64,
    },
    /// Slope falls below [`PipeCheckRule::min_slope`].
    MinSlope {
        /// Pipe slope (`m/m`).
        actual: f64,
        /// Required minimum slope (`m/m`).
        min: f64,
    },
    /// Slope exceeds [`PipeCheckRule::max_slope`].
    MaxSlope {
        /// Pipe slope (`m/m`).
        actual: f64,
        /// Allowed maximum slope (`m/m`).
        max: f64,
    },
    /// Velocity falls below [`PipeCheckRule::min_velocity_ms`] for a non-zero design flow.
    MinVelocity {
        /// Computed velocity (`m/s`).
        actual_ms: f64,
        /// Required minimum velocity (`m/s`).
        min_ms: f64,
    },
    /// Velocity exceeds [`PipeCheckRule::max_velocity_ms`].
    MaxVelocity {
        /// Computed velocity (`m/s`).
        actual_ms: f64,
        /// Allowed maximum velocity (`m/s`).
        max_ms: f64,
    },
    /// Design flow exceeds the full-bore Manning capacity.
    CapacityExceeded {
        /// Design discharge (`m³/s`).
        design_flow_m3s: f64,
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

/// Violation record binding a [`PipeViolationKind`] to a [`GravityPipe::id`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PipeViolation {
    /// Identifier of the violating pipe.
    pub pipe_id: String,
    /// Violation details.
    pub kind: PipeViolationKind,
}

/// Per-pipe hydraulic and geometric result.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PipeHydraulicResult {
    /// Identifier of the evaluated pipe.
    pub pipe_id: String,
    /// Horizontal centre-to-centre length between the end manholes (`m`).
    pub length_m: f64,
    /// Longitudinal slope `(upstream_invert - downstream_invert) / length_m` (`m/m`).
    pub slope: f64,
    /// Full-bore Manning capacity, zero for a flat or adverse pipe (`m³/s`).
    pub full_capacity_m3s: f64,
    /// Full-bore Manning velocity (`m/s`).
    pub full_velocity_ms: f64,
    /// Normal depth at the design flow, equal to the diameter when full or surcharged (`m`).
    pub flow_depth_m: f64,
    /// Velocity at the design flow (`m/s`).
    pub velocity_ms: f64,
    /// Soil cover above the crown at the upstream manhole (`m`).
    pub upstream_cover_m: f64,
    /// Soil cover above the crown at the downstream manhole (`m`).
    pub downstream_cover_m: f64,
    /// Smaller of the two end covers (`m`).
    pub min_cover_m: f64,
    /// Larger of the two end covers (`m`).
    pub max_cover_m: f64,
    /// Hydraulic grade line elevation at the upstream end (`m`).
    pub upstream_hgl_m: f64,
    /// Hydraulic grade line elevation at the downstream end (`m`).
    pub downstream_hgl_m: f64,
    /// Energy grade line elevation at the upstream end (`m`).
    pub upstream_egl_m: f64,
    /// Energy grade line elevation at the downstream end (`m`).
    pub downstream_egl_m: f64,
}

/// Hydraulic analysis and compliance report for a [`PipeNetwork`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PipeNetworkReport {
    /// Hydraulic results for every pipe, in input order.
    pub pipe_results: Vec<PipeHydraulicResult>,
    /// Rule violations, grouped by pipe in input order.
    pub violations: Vec<PipeViolation>,
    /// Total pipe length (`m`).
    pub total_length_m: f64,
    /// `true` when `violations` is empty.
    pub passes_all_checks: bool,
}

/// Directed acyclic gravity pipe network of [`Manhole`] nodes and [`GravityPipe`] edges.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PipeNetwork {
    /// Manholes and outfall structures.
    pub manholes: Vec<Manhole>,
    /// Gravity pipes, each flowing from its upstream to its downstream manhole.
    pub pipes: Vec<GravityPipe>,
}

impl PipeNetwork {
    /// Builds a validated network.
    ///
    /// Checks unique non-empty identifiers, known manhole references, finite inputs, positive
    /// diameters and roughness, non-negative flows, non-zero plan lengths, and acyclic topology.
    pub fn new(manholes: Vec<Manhole>, pipes: Vec<GravityPipe>) -> Result<Self, SewerError> {
        validate_network(&manholes, &pipes)?;
        Ok(Self { manholes, pipes })
    }
}

/// Validates manholes, pipes, and acyclic topology.
pub(super) fn validate_network(
    manholes: &[Manhole],
    pipes: &[GravityPipe],
) -> Result<(), SewerError> {
    if manholes.is_empty() {
        return Err(SewerError::InvalidNetwork(
            "pipe network requires at least one manhole".to_owned(),
        ));
    }
    let index = validate_manholes(manholes)?;
    let mut pipe_ids: HashMap<&str, usize> = HashMap::with_capacity(pipes.len());
    for (idx, pipe) in pipes.iter().enumerate() {
        if pipe.id.is_empty() {
            return Err(SewerError::InvalidNetwork(
                "pipe id must not be empty".to_owned(),
            ));
        }
        if pipe_ids.insert(pipe.id.as_str(), idx).is_some() {
            return Err(SewerError::InvalidNetwork(format!(
                "duplicate pipe id `{}`",
                pipe.id
            )));
        }
        if pipe.from_manhole == pipe.to_manhole {
            return Err(SewerError::InvalidNetwork(format!(
                "pipe `{}` cannot connect manhole `{}` to itself",
                pipe.id, pipe.from_manhole
            )));
        }
        let (from, to) = pipe_ends(&index, pipe)?;
        if plan_length_m(&manholes[from], &manholes[to]) <= 1e-6 {
            return Err(SewerError::InvalidNetwork(format!(
                "pipe `{}` has zero horizontal length between `{}` and `{}`",
                pipe.id, pipe.from_manhole, pipe.to_manhole
            )));
        }
        validate_pipe_values(pipe)?;
    }
    topological_pipe_order(manholes, pipes).map(|_| ())
}

fn validate_manholes(manholes: &[Manhole]) -> Result<HashMap<&str, usize>, SewerError> {
    let mut index: HashMap<&str, usize> = HashMap::with_capacity(manholes.len());
    for (idx, manhole) in manholes.iter().enumerate() {
        if manhole.id.is_empty() {
            return Err(SewerError::InvalidNetwork(
                "manhole id must not be empty".to_owned(),
            ));
        }
        if !manhole.x.is_finite()
            || !manhole.y.is_finite()
            || !manhole.rim_elevation_m.is_finite()
            || !manhole.invert_elevation_m.is_finite()
            || !manhole.diameter_m.is_finite()
            || manhole.diameter_m <= 0.0
        {
            return Err(SewerError::InvalidNetwork(format!(
                "manhole `{}` has non-finite coordinates or elevations, or a non-positive diameter",
                manhole.id
            )));
        }
        if index.insert(manhole.id.as_str(), idx).is_some() {
            return Err(SewerError::InvalidNetwork(format!(
                "duplicate manhole id `{}`",
                manhole.id
            )));
        }
    }
    Ok(index)
}

fn validate_pipe_values(pipe: &GravityPipe) -> Result<(), SewerError> {
    if !pipe.diameter_m.is_finite()
        || pipe.diameter_m <= 0.0
        || !pipe.manning_n.is_finite()
        || pipe.manning_n <= 0.0
        || !pipe.upstream_invert_m.is_finite()
        || !pipe.downstream_invert_m.is_finite()
        || !pipe.design_flow_m3s.is_finite()
        || pipe.design_flow_m3s < 0.0
    {
        return Err(SewerError::InvalidNetwork(format!(
            "pipe `{}` has an invalid diameter_m, manning_n, invert, or design_flow_m3s",
            pipe.id
        )));
    }
    Ok(())
}

/// Maps each manhole identifier to its input index.
pub(super) fn manhole_index(manholes: &[Manhole]) -> HashMap<&str, usize> {
    manholes
        .iter()
        .enumerate()
        .map(|(idx, manhole)| (manhole.id.as_str(), idx))
        .collect()
}

/// Resolves the `(upstream, downstream)` manhole indices of a pipe.
pub(super) fn pipe_ends(
    index: &HashMap<&str, usize>,
    pipe: &GravityPipe,
) -> Result<(usize, usize), SewerError> {
    resolve_ends(index, &pipe.id, &pipe.from_manhole, &pipe.to_manhole)
}

/// Resolves the `(upstream, downstream)` manhole indices of a pipe given by identifiers.
pub(super) fn resolve_ends(
    index: &HashMap<&str, usize>,
    pipe_id: &str,
    from_manhole: &str,
    to_manhole: &str,
) -> Result<(usize, usize), SewerError> {
    let from = index.get(from_manhole).copied().ok_or_else(|| {
        SewerError::InvalidNetwork(format!(
            "pipe `{pipe_id}` references unknown upstream manhole `{from_manhole}`"
        ))
    })?;
    let to = index.get(to_manhole).copied().ok_or_else(|| {
        SewerError::InvalidNetwork(format!(
            "pipe `{pipe_id}` references unknown downstream manhole `{to_manhole}`"
        ))
    })?;
    Ok((from, to))
}

/// Horizontal centre-to-centre distance between two manholes (`m`).
pub(super) fn plan_length_m(from: &Manhole, to: &Manhole) -> f64 {
    ((to.x - from.x).powi(2) + (to.y - from.y).powi(2)).sqrt()
}

/// Returns pipe indices in upstream-to-downstream topological order (Kahn's algorithm).
///
/// Source manholes are visited in input order, so the order is deterministic.
pub(super) fn topological_pipe_order(
    manholes: &[Manhole],
    pipes: &[GravityPipe],
) -> Result<Vec<usize>, SewerError> {
    let index = manhole_index(manholes);
    let mut indegree = vec![0_usize; manholes.len()];
    let mut outgoing: Vec<Vec<(usize, usize)>> = vec![Vec::new(); manholes.len()];
    for (pipe_idx, pipe) in pipes.iter().enumerate() {
        let (from, to) = pipe_ends(&index, pipe)?;
        outgoing[from].push((pipe_idx, to));
        indegree[to] += 1;
    }

    let mut queue: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter_map(|(idx, &degree)| (degree == 0).then_some(idx))
        .collect();
    let mut ordered = Vec::with_capacity(pipes.len());
    let mut visited = 0_usize;
    while let Some(node) = queue.pop_front() {
        visited += 1;
        for &(pipe_idx, next) in &outgoing[node] {
            ordered.push(pipe_idx);
            indegree[next] = indegree[next].saturating_sub(1);
            if indegree[next] == 0 {
                queue.push_back(next);
            }
        }
    }

    if visited != manholes.len() || ordered.len() != pipes.len() {
        return Err(SewerError::InvalidNetwork(
            "gravity pipe network contains a cycle".to_owned(),
        ));
    }
    Ok(ordered)
}
