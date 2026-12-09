//! Steady Manning capacity, normal depth, and backwater HGL/EGL march for a [`PipeNetwork`].

use super::constants::{CAPACITY_TOLERANCE_M3_PER_S, CHECK_TOLERANCE, STANDARD_GRAVITY_M_PER_S2};
use super::error::SewerError;
use super::geometry::{full_bore, solve_circular_normal_flow};
use super::gravity::{
    GravityPipe, Manhole, PipeCheckRule, PipeHydraulicResult, PipeNetwork, PipeNetworkReport,
    PipeViolation, PipeViolationKind, manhole_index, pipe_ends, plan_length_m,
    topological_pipe_order, validate_network,
};

impl PipeNetwork {
    /// Runs the steady design check across the network.
    ///
    /// For each pipe this computes the full-bore Manning capacity `Q = A R^(2/3) S^(1/2) / n`, the
    /// partially-full normal depth and velocity at the design flow, cover depths, and a backwater
    /// HGL/EGL march from the outfalls upstream. Friction slope is `(Q / K_full)²` when the pipe
    /// runs full or its outlet is surcharged, otherwise `(Q / K_flow)²`. The EGL adds the velocity
    /// head `v² / 2g`. Each pipe is then checked against `rules`.
    ///
    /// `outfall_tailwater_m` optionally fixes the HGL (`m`) at manholes without outgoing pipes.
    pub fn analyze(
        &self,
        rules: &PipeCheckRule,
        outfall_tailwater_m: Option<f64>,
    ) -> Result<PipeNetworkReport, SewerError> {
        rules.validate()?;
        validate_tailwater(outfall_tailwater_m)?;
        validate_network(&self.manholes, &self.pipes)?;

        let index = manhole_index(&self.manholes);
        let ends = self
            .pipes
            .iter()
            .map(|pipe| pipe_ends(&index, pipe))
            .collect::<Result<Vec<_>, _>>()?;
        let order = topological_pipe_order(&self.manholes, &self.pipes)?;

        let mut manhole_hgl = vec![f64::NEG_INFINITY; self.manholes.len()];
        if let Some(tailwater) = outfall_tailwater_m {
            let mut has_outgoing = vec![false; self.manholes.len()];
            for &(from, _) in &ends {
                has_outgoing[from] = true;
            }
            for (hgl, outgoing) in manhole_hgl.iter_mut().zip(&has_outgoing) {
                if !outgoing {
                    *hgl = tailwater;
                }
            }
        }

        // Backwater proceeds downstream to upstream (reverse topological order).
        let mut results: Vec<Option<PipeHydraulicResult>> = vec![None; self.pipes.len()];
        for &pipe_idx in order.iter().rev() {
            let pipe = &self.pipes[pipe_idx];
            let (from, to) = ends[pipe_idx];
            let result = evaluate_pipe(
                pipe,
                &self.manholes[from],
                &self.manholes[to],
                manhole_hgl[to],
            );
            manhole_hgl[from] = manhole_hgl[from].max(result.upstream_hgl_m);
            results[pipe_idx] = Some(result);
        }
        let pipe_results = results
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                SewerError::InvalidNetwork("a pipe was not reached by the backwater march".into())
            })?;

        let mut violations = Vec::new();
        for ((pipe, &(from, to)), result) in self.pipes.iter().zip(&ends).zip(&pipe_results) {
            push_violations(
                pipe,
                result,
                [&self.manholes[from], &self.manholes[to]],
                rules,
                &mut violations,
            );
        }
        let total_length_m: f64 = pipe_results.iter().map(|result| result.length_m).sum();
        let passes_all_checks = violations.is_empty();
        Ok(PipeNetworkReport {
            pipe_results,
            violations,
            total_length_m,
            passes_all_checks,
        })
    }
}

/// Rejects a non-finite outfall tailwater elevation.
pub(super) fn validate_tailwater(outfall_tailwater_m: Option<f64>) -> Result<(), SewerError> {
    match outfall_tailwater_m {
        Some(tailwater) if !tailwater.is_finite() => Err(SewerError::InvalidBoundary(format!(
            "outfall_tailwater_m must be finite, got {tailwater}"
        ))),
        _ => Ok(()),
    }
}

/// Evaluates one pipe given the governing HGL (`m`) at its downstream manhole.
fn evaluate_pipe(
    pipe: &GravityPipe,
    from: &Manhole,
    to: &Manhole,
    downstream_boundary_hgl_m: f64,
) -> PipeHydraulicResult {
    let length_m = plan_length_m(from, to);
    let slope = (pipe.upstream_invert_m - pipe.downstream_invert_m) / length_m;
    let full = full_bore(pipe.diameter_m, pipe.manning_n);
    let full_capacity_m3s = if slope > 0.0 {
        full.conveyance_m3_per_s * slope.sqrt()
    } else {
        0.0
    };
    let full_velocity_ms = full_capacity_m3s / full.area_m2;
    let normal = solve_circular_normal_flow(
        pipe.diameter_m,
        pipe.manning_n,
        slope,
        pipe.design_flow_m3s,
        full_capacity_m3s,
        full,
    );
    let flow_depth_m = normal.depth_m;
    let velocity_ms = normal.velocity_m_per_s;

    let downstream_hgl_m = downstream_boundary_hgl_m.max(pipe.downstream_invert_m + flow_depth_m);
    let outlet_surcharged =
        downstream_hgl_m >= pipe.downstream_invert_m + pipe.diameter_m - CHECK_TOLERANCE;
    let friction_slope = if pipe.design_flow_m3s <= 0.0 {
        0.0
    } else if outlet_surcharged || pipe.design_flow_m3s >= full_capacity_m3s {
        (pipe.design_flow_m3s / full.conveyance_m3_per_s).powi(2)
    } else if normal.conveyance_m3_per_s > 1e-15 {
        (pipe.design_flow_m3s / normal.conveyance_m3_per_s).powi(2)
    } else {
        slope.max(0.0)
    };
    let upstream_hgl_m =
        (downstream_hgl_m + friction_slope * length_m).max(pipe.upstream_invert_m + flow_depth_m);
    let velocity_head_m = velocity_ms * velocity_ms / (2.0 * STANDARD_GRAVITY_M_PER_S2);

    let upstream_cover_m = from.rim_elevation_m - (pipe.upstream_invert_m + pipe.diameter_m);
    let downstream_cover_m = to.rim_elevation_m - (pipe.downstream_invert_m + pipe.diameter_m);
    PipeHydraulicResult {
        pipe_id: pipe.id.clone(),
        length_m,
        slope,
        full_capacity_m3s,
        full_velocity_ms,
        flow_depth_m,
        velocity_ms,
        upstream_cover_m,
        downstream_cover_m,
        min_cover_m: upstream_cover_m.min(downstream_cover_m),
        max_cover_m: upstream_cover_m.max(downstream_cover_m),
        upstream_hgl_m,
        downstream_hgl_m,
        upstream_egl_m: upstream_hgl_m + velocity_head_m,
        downstream_egl_m: downstream_hgl_m + velocity_head_m,
    }
}

/// Appends every [`PipeCheckRule`] violation of one pipe. `ends` is `[upstream, downstream]`.
fn push_violations(
    pipe: &GravityPipe,
    result: &PipeHydraulicResult,
    ends: [&Manhole; 2],
    rules: &PipeCheckRule,
    out: &mut Vec<PipeViolation>,
) {
    let tol = CHECK_TOLERANCE;
    let mut kinds = Vec::new();
    if result.min_cover_m < rules.min_cover_m - tol {
        kinds.push(PipeViolationKind::MinCover {
            actual_m: result.min_cover_m,
            min_m: rules.min_cover_m,
        });
    }
    if result.max_cover_m > rules.max_cover_m + tol {
        kinds.push(PipeViolationKind::MaxCover {
            actual_m: result.max_cover_m,
            max_m: rules.max_cover_m,
        });
    }
    if result.slope < rules.min_slope - tol {
        kinds.push(PipeViolationKind::MinSlope {
            actual: result.slope,
            min: rules.min_slope,
        });
    }
    if result.slope > rules.max_slope + tol {
        kinds.push(PipeViolationKind::MaxSlope {
            actual: result.slope,
            max: rules.max_slope,
        });
    }
    if pipe.design_flow_m3s > 0.0 && result.velocity_ms < rules.min_velocity_ms - tol {
        kinds.push(PipeViolationKind::MinVelocity {
            actual_ms: result.velocity_ms,
            min_ms: rules.min_velocity_ms,
        });
    }
    if result.velocity_ms > rules.max_velocity_ms + tol {
        kinds.push(PipeViolationKind::MaxVelocity {
            actual_ms: result.velocity_ms,
            max_ms: rules.max_velocity_ms,
        });
    }
    if pipe.design_flow_m3s > result.full_capacity_m3s + CAPACITY_TOLERANCE_M3_PER_S {
        kinds.push(PipeViolationKind::CapacityExceeded {
            design_flow_m3s: pipe.design_flow_m3s,
            full_capacity_m3s: result.full_capacity_m3s,
        });
    }
    for (hgl_m, manhole) in [
        (result.upstream_hgl_m, ends[0]),
        (result.downstream_hgl_m, ends[1]),
    ] {
        if hgl_m > manhole.rim_elevation_m + tol {
            kinds.push(PipeViolationKind::Surcharged {
                hgl_m,
                rim_elevation_m: manhole.rim_elevation_m,
            });
        }
    }
    out.extend(kinds.into_iter().map(|kind| PipeViolation {
        pipe_id: pipe.id.clone(),
        kind,
    }));
}
