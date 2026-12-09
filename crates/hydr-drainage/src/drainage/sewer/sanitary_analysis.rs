//! Sanitary load routing, hydraulic delegation, backdrop detection, and code checks.

use super::backwater::validate_tailwater;
use super::constants::{
    CAPACITY_TOLERANCE_M3_PER_S, CHECK_TOLERANCE, STANDARD_GRAVITY_M_PER_S2,
    WATER_DENSITY_KG_PER_M3,
};
use super::design_code::SewerDesignCode;
use super::error::SewerError;
use super::geometry::circular_flow_geometry;
use super::gravity::{
    Manhole, PipeCheckRule, PipeHydraulicResult, PipeNetwork, manhole_index, plan_length_m,
    resolve_ends, topological_pipe_order,
};
use super::sanitary::{
    ManholeScheduleRow, SewerNetwork, SewerNetworkReport, SewerPipe, SewerPipeScheduleRow,
    SewerViolation, SewerViolationKind,
};

/// Routed sanitary load carried by one pipe.
#[derive(Clone, Copy, Debug, Default)]
struct PipeLoad {
    cumulative_pe: f64,
    cumulative_length_m: f64,
    adwf_m3s: f64,
    peak_factor: f64,
    pdwf_m3s: f64,
    infiltration_m3s: f64,
    point_flow_m3s: f64,
    pwwf_m3s: f64,
}

/// Network-wide view shared by the analysis steps.
struct Layout<'a> {
    manholes: &'a [Manhole],
    /// `(upstream, downstream)` manhole indices per pipe, in input order.
    ends: Vec<(usize, usize)>,
    /// Number of outgoing pipes per manhole.
    outgoing: Vec<usize>,
    local_pe: Vec<f64>,
    local_point_l_s: Vec<f64>,
}

impl SewerNetwork {
    /// Routes loads, solves hydraulics, flags backdrops, and checks `code`.
    ///
    /// Population equivalent, upstream sewer length, and point flow accumulate down the network
    /// and split equally among a manhole's outgoing pipes. Each pipe's peak wet weather flow is
    /// `ADWF × PFF + infiltration + point flow`. That flow drives the [`PipeNetwork`] normal
    /// depth and backwater solution. Tractive shear is `τ = ρ g R S` at the normal depth.
    ///
    /// `outfall_tailwater_m` optionally fixes the HGL (`m`) at manholes without outgoing pipes.
    pub fn analyze(
        &self,
        code: &SewerDesignCode,
        outfall_tailwater_m: Option<f64>,
    ) -> Result<SewerNetworkReport, SewerError> {
        code.validate()?;
        validate_tailwater(outfall_tailwater_m)?;
        self.validate_structure()?;

        let index = manhole_index(&self.manholes);
        let (local_pe, local_point_l_s) = self.local_loads(&index)?;
        let ends = self
            .pipes
            .iter()
            .map(|pipe| resolve_ends(&index, &pipe.id, &pipe.from_manhole, &pipe.to_manhole))
            .collect::<Result<Vec<_>, _>>()?;
        let mut outgoing = vec![0_usize; self.manholes.len()];
        for &(from, _) in &ends {
            outgoing[from] += 1;
        }
        let layout = Layout {
            manholes: &self.manholes,
            ends,
            outgoing,
            local_pe,
            local_point_l_s,
        };

        let order = topological_pipe_order(&self.manholes, &self.gravity_pipes(None))?;
        let (loads, manhole_cumulative_pe) = route_loads(code, &layout, &order);
        let flows: Vec<f64> = loads.iter().map(|load| load.pwwf_m3s).collect();
        let hydraulic_rules = PipeCheckRule {
            min_cover_m: code.min_cover_m,
            max_cover_m: code.max_cover_m,
            min_slope: 0.0,
            max_slope: 100.0,
            min_velocity_ms: code.min_velocity_ms,
            max_velocity_ms: code.max_velocity_ms,
        };
        let gravity_pipes = self.gravity_pipes(Some(flows.as_slice()));
        let gravity_network = PipeNetwork::new(self.manholes.clone(), gravity_pipes)?;
        let hydraulics = gravity_network.analyze(&hydraulic_rules, outfall_tailwater_m)?;

        let mut pipe_schedule = Vec::with_capacity(self.pipes.len());
        let mut violations = Vec::new();
        let mut outfall_pwwf_m3s = 0.0;
        for (((pipe, &(from, to)), hyd), load) in self
            .pipes
            .iter()
            .zip(&layout.ends)
            .zip(&hydraulics.pipe_results)
            .zip(&loads)
        {
            if layout.outgoing[to] == 0 {
                outfall_pwwf_m3s += load.pwwf_m3s;
            }
            let row = pipe_row(pipe, hyd, load);
            let ends = [&self.manholes[from], &self.manholes[to]];
            push_violations(&row, hyd, ends, code, &mut violations);
            pipe_schedule.push(row);
        }
        outfall_pwwf_m3s += outfall_local_pwwf(code, &layout, &manhole_cumulative_pe);

        let manhole_schedule = manhole_schedule(
            code,
            &layout,
            &self.pipes,
            &hydraulics.pipe_results,
            &manhole_cumulative_pe,
            outfall_tailwater_m,
        );
        let backdrop_manholes = manhole_schedule
            .iter()
            .filter(|row| row.requires_backdrop)
            .map(|row| row.manhole_id.clone())
            .collect();
        let passes_all_checks = violations.is_empty();
        Ok(SewerNetworkReport {
            code_name: code.name.clone(),
            manhole_schedule,
            pipe_schedule,
            violations,
            backdrop_manholes,
            total_length_m: hydraulics.total_length_m,
            total_pe: layout.local_pe.iter().sum(),
            outfall_pwwf_m3s,
            passes_all_checks,
        })
    }
}

/// Accumulates loads upstream to downstream. Returns per-pipe loads and per-manhole cumulative
/// population equivalent.
fn route_loads(
    code: &SewerDesignCode,
    layout: &Layout<'_>,
    order: &[usize],
) -> (Vec<PipeLoad>, Vec<f64>) {
    let flow = &code.flow_config;
    let mut manhole_pe = layout.local_pe.clone();
    let mut manhole_length_m = vec![0.0_f64; layout.manholes.len()];
    let mut manhole_point_l_s = layout.local_point_l_s.clone();
    let mut loads = vec![PipeLoad::default(); layout.ends.len()];

    for &pipe_idx in order {
        let (from, to) = layout.ends[pipe_idx];
        let length_m = plan_length_m(&layout.manholes[from], &layout.manholes[to]);
        let share = 1.0 / (layout.outgoing[from].max(1) as f64);
        let pe = manhole_pe[from] * share;
        let cumulative_length_m = manhole_length_m[from] * share + length_m;
        let point_l_s = manhole_point_l_s[from] * share;

        manhole_pe[to] += pe;
        manhole_length_m[to] += cumulative_length_m;
        manhole_point_l_s[to] += point_l_s;

        let adwf_m3s = flow.adwf_m3s(pe);
        let peak_factor = flow.peak_formula.peak_factor(pe);
        let pdwf_m3s = adwf_m3s * peak_factor;
        let infiltration_m3s = flow.infiltration_m3s(cumulative_length_m);
        let point_flow_m3s = point_l_s / 1000.0;
        loads[pipe_idx] = PipeLoad {
            cumulative_pe: pe,
            cumulative_length_m,
            adwf_m3s,
            peak_factor,
            pdwf_m3s,
            infiltration_m3s,
            point_flow_m3s,
            pwwf_m3s: pdwf_m3s + infiltration_m3s + point_flow_m3s,
        };
    }
    (loads, manhole_pe)
}

/// Peak flow of local loads entering at terminal outfall manholes (`m³/s`).
///
/// Keeps `total_pe` and `outfall_pwwf_m3s` consistent when a load enters at an outfall.
fn outfall_local_pwwf(code: &SewerDesignCode, layout: &Layout<'_>, cumulative_pe: &[f64]) -> f64 {
    let flow = &code.flow_config;
    let mut total = 0.0;
    let manholes = layout
        .local_pe
        .iter()
        .zip(&layout.local_point_l_s)
        .zip(&layout.outgoing)
        .zip(cumulative_pe);
    for (((&pe, &point_l_s), &outgoing), &through_pe) in manholes {
        if outgoing == 0 && (pe > 0.0 || point_l_s > 0.0) {
            let peak_factor = flow.peak_formula.peak_factor(through_pe);
            total += flow.adwf_m3s(pe) * peak_factor + point_l_s / 1000.0;
        }
    }
    total
}

/// Builds the schedule row of one pipe from its load and hydraulic result.
fn pipe_row(pipe: &SewerPipe, hyd: &PipeHydraulicResult, load: &PipeLoad) -> SewerPipeScheduleRow {
    let (_, hydraulic_radius_m) = circular_flow_geometry(pipe.diameter_m, hyd.flow_depth_m);
    let tractive_shear_pa = if hyd.slope > 0.0 && hyd.flow_depth_m > 0.0 {
        WATER_DENSITY_KG_PER_M3 * STANDARD_GRAVITY_M_PER_S2 * hydraulic_radius_m * hyd.slope
    } else {
        0.0
    };
    SewerPipeScheduleRow {
        pipe_id: pipe.id.clone(),
        from_manhole: pipe.from_manhole.clone(),
        to_manhole: pipe.to_manhole.clone(),
        material: pipe.material.clone(),
        diameter_m: pipe.diameter_m,
        length_m: hyd.length_m,
        upstream_invert_m: pipe.upstream_invert_m,
        downstream_invert_m: pipe.downstream_invert_m,
        slope: hyd.slope,
        slope_one_in: (hyd.slope > 1e-12).then_some(1.0 / hyd.slope),
        cumulative_pe: load.cumulative_pe,
        cumulative_length_m: load.cumulative_length_m,
        adwf_m3s: load.adwf_m3s,
        peak_factor: load.peak_factor,
        pdwf_m3s: load.pdwf_m3s,
        infiltration_m3s: load.infiltration_m3s,
        point_flow_m3s: load.point_flow_m3s,
        pwwf_m3s: load.pwwf_m3s,
        full_capacity_m3s: hyd.full_capacity_m3s,
        full_velocity_ms: hyd.full_velocity_ms,
        flow_depth_m: hyd.flow_depth_m,
        depth_ratio_d_over_d: hyd.flow_depth_m / pipe.diameter_m,
        velocity_ms: hyd.velocity_ms,
        hydraulic_radius_m,
        tractive_shear_pa,
        upstream_cover_m: hyd.upstream_cover_m,
        downstream_cover_m: hyd.downstream_cover_m,
        upstream_hgl_m: hyd.upstream_hgl_m,
        downstream_hgl_m: hyd.downstream_hgl_m,
        upstream_egl_m: hyd.upstream_egl_m,
        downstream_egl_m: hyd.downstream_egl_m,
    }
}

/// Appends every design code violation of one pipe. `ends` is `[upstream, downstream]`.
fn push_violations(
    row: &SewerPipeScheduleRow,
    hyd: &PipeHydraulicResult,
    ends: [&Manhole; 2],
    code: &SewerDesignCode,
    out: &mut Vec<SewerViolation>,
) {
    let tol = CHECK_TOLERANCE;
    let flowing = row.pwwf_m3s > 0.0;
    let mut kinds = Vec::new();
    if row.diameter_m < code.min_public_diameter_m - tol {
        kinds.push(SewerViolationKind::MinDiameter {
            actual_m: row.diameter_m,
            min_m: code.min_public_diameter_m,
        });
    }
    if row.slope <= 0.0 {
        kinds.push(SewerViolationKind::AdverseSlope {
            actual_slope: row.slope,
        });
    }
    if flowing && row.depth_ratio_d_over_d > code.max_depth_ratio_d_over_d + tol {
        kinds.push(SewerViolationKind::MaxDepthRatio {
            actual_ratio: row.depth_ratio_d_over_d,
            max_ratio: code.max_depth_ratio_d_over_d,
        });
    }
    if flowing && row.velocity_ms < code.min_velocity_ms - tol {
        kinds.push(SewerViolationKind::MinVelocity {
            actual_ms: row.velocity_ms,
            min_ms: code.min_velocity_ms,
        });
    }
    if row.velocity_ms > code.max_velocity_ms + tol {
        kinds.push(SewerViolationKind::MaxVelocity {
            actual_ms: row.velocity_ms,
            max_ms: code.max_velocity_ms,
        });
    }
    if flowing && row.tractive_shear_pa < code.min_tractive_shear_pa - tol {
        kinds.push(SewerViolationKind::MinTractiveShear {
            actual_pa: row.tractive_shear_pa,
            min_pa: code.min_tractive_shear_pa,
        });
    }
    if hyd.min_cover_m < code.min_cover_m - tol {
        kinds.push(SewerViolationKind::MinCover {
            actual_m: hyd.min_cover_m,
            min_m: code.min_cover_m,
        });
    }
    if hyd.max_cover_m > code.max_cover_m + tol {
        kinds.push(SewerViolationKind::MaxCover {
            actual_m: hyd.max_cover_m,
            max_m: code.max_cover_m,
        });
    }
    if row.length_m > code.max_manhole_spacing_m + tol {
        kinds.push(SewerViolationKind::MaxManholeSpacing {
            actual_m: row.length_m,
            max_m: code.max_manhole_spacing_m,
        });
    }
    if row.pwwf_m3s > row.full_capacity_m3s + CAPACITY_TOLERANCE_M3_PER_S {
        kinds.push(SewerViolationKind::CapacityExceeded {
            pwwf_m3s: row.pwwf_m3s,
            full_capacity_m3s: row.full_capacity_m3s,
        });
    }
    for (hgl_m, manhole) in [
        (row.upstream_hgl_m, ends[0]),
        (row.downstream_hgl_m, ends[1]),
    ] {
        if hgl_m > manhole.rim_elevation_m + tol {
            kinds.push(SewerViolationKind::Surcharged {
                hgl_m,
                rim_elevation_m: manhole.rim_elevation_m,
            });
        }
    }
    out.extend(kinds.into_iter().map(|kind| SewerViolation {
        pipe_id: row.pipe_id.clone(),
        kind,
    }));
}

/// Builds manhole schedule rows with governing HGL and backdrop drops.
///
/// The outlet invert is the lowest upstream invert of the manhole's outgoing pipes, or the
/// manhole floor for an outfall. A sumped floor therefore never inflates the drop.
fn manhole_schedule(
    code: &SewerDesignCode,
    layout: &Layout<'_>,
    pipes: &[SewerPipe],
    results: &[PipeHydraulicResult],
    cumulative_pe: &[f64],
    outfall_tailwater_m: Option<f64>,
) -> Vec<ManholeScheduleRow> {
    let count = layout.manholes.len();
    let mut hgl = vec![f64::NEG_INFINITY; count];
    let mut outlet_invert: Vec<Option<f64>> = vec![None; count];
    for ((pipe, &(from, to)), hyd) in pipes.iter().zip(&layout.ends).zip(results) {
        hgl[from] = hgl[from].max(hyd.upstream_hgl_m);
        hgl[to] = hgl[to].max(hyd.downstream_hgl_m);
        let invert = pipe.upstream_invert_m;
        outlet_invert[from] = Some(outlet_invert[from].map_or(invert, |cur| cur.min(invert)));
    }
    let mut max_drop_m = vec![0.0_f64; count];
    for (pipe, &(_, to)) in pipes.iter().zip(&layout.ends) {
        let outlet = outlet_invert[to].unwrap_or(layout.manholes[to].invert_elevation_m);
        let drop_m = (pipe.downstream_invert_m - outlet).max(0.0);
        if drop_m > max_drop_m[to] {
            max_drop_m[to] = drop_m;
        }
    }

    layout
        .manholes
        .iter()
        .enumerate()
        .map(|(idx, manhole)| {
            let hgl_m = if hgl[idx].is_finite() {
                hgl[idx]
            } else {
                outfall_tailwater_m
                    .unwrap_or(manhole.invert_elevation_m)
                    .max(manhole.invert_elevation_m)
            };
            ManholeScheduleRow {
                manhole_id: manhole.id.clone(),
                x: manhole.x,
                y: manhole.y,
                rim_elevation_m: manhole.rim_elevation_m,
                invert_elevation_m: manhole.invert_elevation_m,
                depth_m: manhole.rim_elevation_m - manhole.invert_elevation_m,
                diameter_m: manhole.diameter_m,
                local_pe: layout.local_pe[idx],
                cumulative_pe: cumulative_pe[idx],
                local_point_flow_l_s: layout.local_point_l_s[idx],
                hgl_m,
                max_incoming_drop_m: max_drop_m[idx],
                requires_backdrop: max_drop_m[idx]
                    >= code.backdrop_drop_threshold_m - CHECK_TOLERANCE,
            }
        })
        .collect()
}
