//! Opt-in 2D subsurface baseflow routing and valley exfiltration.
//!
//! Couples per-cell surface infiltration to a topographically routed subsurface
//! reservoir along D8 steepest-descent paths. Infiltrated hillslope water recharges
//! subsurface storage, seeps downslope at a characteristic celerity, and exfiltrates
//! back to the 2D surface only on masked valley/channel cells with an exponential
//! recession time constant.

use crate::contract::EngineError;
use crate::model::Domain;

/// Configuration for opt-in 2D subsurface baseflow return.
#[derive(Clone, Debug, PartialEq)]
pub struct BaseflowConfig {
    /// Fraction of surface infiltration entering the active subsurface baseflow store, in `[0.0, 1.0]`.
    /// The remainder `(1.0 - recharge_fraction)` exits as deep percolation.
    pub recharge_fraction: f64,
    /// Exponential baseflow recession time constant in seconds (`> 0.0`).
    pub recession_time_s: f64,
    /// Characteristic downslope lateral seepage celerity in m/s (`>= 0.0`).
    pub lateral_seepage_m_per_s: f64,
    /// Per-cell boolean mask (`len == domain.grid().cell_count()`): `true` marks valley/channel cells
    /// where subsurface storage exfiltrates back to the surface.
    pub exfiltration_mask: Vec<bool>,
    /// Optional initial subsurface storage per cell in metres (`>= 0.0`). Defaults to `0.0`.
    pub initial_storage_m: Option<Vec<f64>>,
}

/// Precomputed D8 subsurface routing graph and baseflow parameters for a [`Domain`].
#[derive(Clone, Debug, PartialEq)]
pub struct SubsurfaceBaseflow {
    cell_count: usize,
    recharge_fraction: f64,
    recession_time_s: f64,
    lateral_seepage_m_per_s: f64,
    active: Vec<bool>,
    exfiltration_mask: Vec<bool>,
    /// For each cell, `Some((downstream_index, distance_m))` for the steepest strictly lower active D8 neighbor.
    downstream: Vec<Option<(usize, f64)>>,
    /// Active cell indices sorted in strictly descending bed-elevation order (DAG topological order).
    topo_order: Vec<usize>,
    /// Validated initial subsurface storage in metres.
    initial_storage_m: Vec<f64>,
}

impl SubsurfaceBaseflow {
    /// Builds and checks a subsurface baseflow routing graph for `domain`.
    ///
    /// # Errors
    /// Rejects out-of-range parameters, mismatched mask/storage lengths, or nonfinite/negative storage.
    pub fn new(domain: &Domain, config: BaseflowConfig) -> Result<Self, EngineError> {
        let cell_count = domain.grid().cell_count();
        if !config.recharge_fraction.is_finite() || !(0.0..=1.0).contains(&config.recharge_fraction)
        {
            return Err(EngineError::rejected(
                "baseflow",
                format!(
                    "recharge_fraction={}: supply a finite fraction in [0.0, 1.0]",
                    config.recharge_fraction
                ),
            ));
        }
        if !config.recession_time_s.is_finite() || config.recession_time_s <= 0.0 {
            return Err(EngineError::rejected(
                "baseflow",
                format!(
                    "recession_time_s={}: supply a finite positive recession time",
                    config.recession_time_s
                ),
            ));
        }
        if !config.lateral_seepage_m_per_s.is_finite() || config.lateral_seepage_m_per_s < 0.0 {
            return Err(EngineError::rejected(
                "baseflow",
                format!(
                    "lateral_seepage_m_per_s={}: supply a finite nonnegative celerity",
                    config.lateral_seepage_m_per_s
                ),
            ));
        }
        if config.exfiltration_mask.len() != cell_count {
            return Err(EngineError::rejected(
                "baseflow",
                format!(
                    "exfiltration_mask len {} != cell_count {cell_count}",
                    config.exfiltration_mask.len()
                ),
            ));
        }
        let active = domain.active().to_vec();
        let initial_storage_m = match config.initial_storage_m {
            Some(storage) => {
                if storage.len() != cell_count {
                    return Err(EngineError::rejected(
                        "baseflow",
                        format!(
                            "initial_storage_m len {} != cell_count {cell_count}",
                            storage.len()
                        ),
                    ));
                }
                for (cell, &value) in storage.iter().enumerate() {
                    if !value.is_finite() || value < 0.0 {
                        return Err(EngineError::rejected(
                            "baseflow",
                            format!(
                                "cell={cell}, initial_storage_m={value}: supply finite nonnegative storage"
                            ),
                        ));
                    }
                    if !active[cell] && value != 0.0 {
                        return Err(EngineError::rejected(
                            "baseflow",
                            format!(
                                "cell={cell}: inactive cells require zero initial baseflow storage"
                            ),
                        ));
                    }
                }
                storage
            }
            None => vec![0.0; cell_count],
        };

        let (nx, ny) = domain.grid().dimensions();
        let (dx, dy) = domain.grid().spacing();
        let bed = domain.bed();
        let mut downstream = vec![None; cell_count];
        let mut topo_order = Vec::with_capacity(cell_count);

        for row in 0..ny {
            for col in 0..nx {
                let idx = row * nx + col;
                if !active[idx] {
                    continue;
                }
                topo_order.push(idx);
                let z = bed[idx];
                let mut best: Option<(usize, f64, f64)> = None; // (neighbor, dist, slope)
                for dr in -1_isize..=1 {
                    for dc in -1_isize..=1 {
                        if dr == 0 && dc == 0 {
                            continue;
                        }
                        let nr = row as isize + dr;
                        let nc = col as isize + dc;
                        if nr < 0 || nr >= ny as isize || nc < 0 || nc >= nx as isize {
                            continue;
                        }
                        let nidx = nr as usize * nx + nc as usize;
                        if !active[nidx] {
                            continue;
                        }
                        let dz = z - bed[nidx];
                        if dz <= 0.0 {
                            continue;
                        }
                        let dist = ((dc as f64 * dx).powi(2) + (dr as f64 * dy).powi(2)).sqrt();
                        let slope = dz / dist;
                        let replace = match best {
                            None => true,
                            Some((_, _, best_slope)) => slope > best_slope,
                        };
                        if replace {
                            best = Some((nidx, dist, slope));
                        }
                    }
                }
                if let Some((nidx, dist, _)) = best {
                    downstream[idx] = Some((nidx, dist));
                }
            }
        }

        // Strict descending bed elevation guarantees every D8 edge points to an unvisited cell.
        topo_order.sort_by(|&a, &b| bed[b].total_cmp(&bed[a]).then_with(|| a.cmp(&b)));

        let exfiltration_mask = config
            .exfiltration_mask
            .into_iter()
            .zip(&active)
            .map(|(mask, &is_active)| mask && is_active)
            .collect();

        Ok(Self {
            cell_count,
            recharge_fraction: config.recharge_fraction,
            recession_time_s: config.recession_time_s,
            lateral_seepage_m_per_s: config.lateral_seepage_m_per_s,
            active,
            exfiltration_mask,
            downstream,
            topo_order,
            initial_storage_m,
        })
    }

    /// Returns the number of grid cells.
    pub fn cell_count(&self) -> usize {
        self.cell_count
    }

    /// Returns the configured recharge fraction in `[0.0, 1.0]`.
    pub fn recharge_fraction(&self) -> f64 {
        self.recharge_fraction
    }

    /// Returns the configured recession time constant in seconds.
    pub fn recession_time_s(&self) -> f64 {
        self.recession_time_s
    }

    /// Returns the configured lateral seepage celerity in m/s.
    pub fn lateral_seepage_m_per_s(&self) -> f64 {
        self.lateral_seepage_m_per_s
    }

    /// Returns the validated initial subsurface storage in metres.
    pub fn initial_storage_m(&self) -> &[f64] {
        &self.initial_storage_m
    }

    /// Advances subsurface storage over `dt` (seconds) given per-cell surface infiltration depths (`m`).
    ///
    /// Returns `(next_storage_m, exfiltrated_depth_m)`. Unconditionally stable and mass-conserving:
    /// `sum(next_storage_m) + sum(exfiltrated_depth_m) == sum(current_storage_m) + recharge_fraction * sum(infiltration_m)`
    /// to floating-point precision.
    pub fn step(
        &self,
        current_storage_m: &[f64],
        infiltration_m: &[f64],
        dt: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        debug_assert_eq!(current_storage_m.len(), self.cell_count);
        debug_assert_eq!(infiltration_m.len(), self.cell_count);

        let mut next = vec![0.0; self.cell_count];
        let mut exfil = vec![0.0; self.cell_count];

        for cell in 0..self.cell_count {
            if !self.active[cell] {
                continue;
            }
            let recharge = if self.recharge_fraction > 0.0 && infiltration_m[cell] > 0.0 {
                self.recharge_fraction * infiltration_m[cell]
            } else {
                0.0
            };
            next[cell] = current_storage_m[cell] + recharge;
        }

        if dt <= 0.0 {
            return (next, exfil);
        }

        let inv_tau = 1.0 / self.recession_time_s;
        for &cell in &self.topo_order {
            let s = next[cell];
            if s <= 0.0 {
                continue;
            }
            let k_ex = if self.exfiltration_mask[cell] {
                inv_tau
            } else {
                0.0
            };
            let k_lat = match self.downstream[cell] {
                Some((_, dist)) if self.lateral_seepage_m_per_s > 0.0 => {
                    self.lateral_seepage_m_per_s / dist
                }
                _ => 0.0,
            };
            let k_tot = k_ex + k_lat;
            if k_tot <= 0.0 {
                continue;
            }
            let frac = (-(-k_tot * dt).exp_m1()).clamp(0.0, 1.0);
            let out = s * frac;
            let to_exfil = if k_ex > 0.0 {
                out * (k_ex / k_tot)
            } else {
                0.0
            };
            let to_lat = out - to_exfil;
            next[cell] = (s - out).max(0.0);
            exfil[cell] = to_exfil;
            if to_lat > 0.0
                && let Some((downstream_cell, _)) = self.downstream[cell]
            {
                next[downstream_cell] += to_lat;
            }
        }

        (next, exfil)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{BoundaryConditions, ForcingInterval, ForcingSchedule, SolverConfig};
    use crate::grid::CartesianGrid;
    use crate::model::{CellState, Domain, FlowState, SpatialReference};
    use crate::soil::{LandCell, LandModel, ModifiedGreenAmptParameters, SoilState};
    use crate::solver::{InitialState, Solver, SolverSetup};
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

    fn sloped_valley_setup(
        rain_burst_m_per_s: f64,
        burst_end_s: f64,
        total_end_s: f64,
    ) -> TestResult<SolverSetup> {
        // 5x1 hillslope draining into cell 4 (valley floor): bed = [4, 3, 2, 1, 0] m.
        let grid = CartesianGrid::new(5, 1, 100.0, 100.0)?;
        let domain = Domain::new(
            grid,
            vec![4.0, 3.0, 2.0, 1.0, 0.0],
            vec![0.05; 5],
            vec![true; 5],
            SpatialReference::new("projected".into(), "datum".into(), [0.0; 2])?,
        )?;
        let boundaries = BoundaryConditions::impermeable_walls();
        let intervals = vec![
            ForcingInterval {
                start: 0.0,
                end: burst_end_s,
                rain: vec![rain_burst_m_per_s; 5],
                potential_evaporation: vec![0.0; 5],
                withdrawal: vec![0.0; 5],
                boundaries: Vec::new(),
            },
            ForcingInterval {
                start: burst_end_s,
                end: total_end_s,
                rain: vec![0.0; 5],
                potential_evaporation: vec![0.0; 5],
                withdrawal: vec![0.0; 5],
                boundaries: Vec::new(),
            },
        ];
        let forcing = ForcingSchedule::new(&domain, &boundaries, intervals)?;
        // Pervious hillslope (cells 0..4), impervious valley floor (cell 4) to isolate exfiltration.
        let soil_params = ModifiedGreenAmptParameters::from_native(0.10, 5e-5, 0.30)?;
        let land = LandModel::new(
            &domain,
            vec![
                LandCell::ModifiedGreenAmpt(soil_params),
                LandCell::ModifiedGreenAmpt(soil_params),
                LandCell::ModifiedGreenAmpt(soil_params),
                LandCell::ModifiedGreenAmpt(soil_params),
                LandCell::Impervious,
            ],
        )?;
        let config = SolverConfig {
            max_step: 60.0,
            ..SolverConfig::default()
        };
        Ok(SolverSetup {
            domain,
            land,
            boundaries,
            forcing,
            config,
        })
    }

    #[test]
    fn baseflow_conserves_total_surface_plus_subsurface_mass() -> TestResult {
        let setup = sloped_valley_setup(2e-5, 300.0, 1200.0)?;
        let area = setup.domain.grid().cell_area();
        let initial = InitialState {
            time: 0.0,
            flow: FlowState::new(&setup.domain, vec![CellState::default(); 5])?,
            soil: SoilState::initialized(&setup.land)?,
        };
        let bf_config = BaseflowConfig {
            recharge_fraction: 0.75,
            recession_time_s: 600.0,
            lateral_seepage_m_per_s: 0.5,
            exfiltration_mask: vec![false, false, false, false, true],
            initial_storage_m: None,
        };
        let mut solver =
            Solver::<CpuRuntime>::new(CpuClient::new(CpuDevice::new()), setup, initial)?
                .with_baseflow(bf_config)?;

        solver.advance_to(1200.0, 10_000)?;
        let ledger = solver.ledger();
        let subsurface_m3: f64 = solver
            .baseflow_storage()
            .ok_or("baseflow storage must be present")?
            .iter()
            .sum::<f64>()
            * area;
        let deep_loss_m3 = 0.25 * ledger.infiltration;
        let total_accounted = ledger.storage + subsurface_m3 + deep_loss_m3;
        let expected = ledger.rain + ledger.water_adjustment;
        let mass_error = (total_accounted - expected).abs();
        assert!(
            ledger.baseflow_in_m3 > 0.0,
            "valley must receive baseflow exfiltration"
        );
        assert!(
            mass_error < 1e-6 * expected.max(1.0),
            "coupled mass mismatch: total_accounted={total_accounted}, expected={expected}, diff={mass_error}"
        );
        assert!(
            ledger.residual.abs() < 1e-6 * expected.max(1.0),
            "surface water ledger residual too large: {}",
            ledger.residual
        );

        // Standalone snapshot round-trip must succeed with baseflow accounting intact.
        let data = solver.snapshot().data()?;
        let full_setup = sloped_valley_setup(2e-5, 300.0, 1200.0)?;
        let mut restored = Solver::<CpuRuntime>::new(
            CpuClient::new(CpuDevice::new()),
            full_setup,
            InitialState {
                time: 0.0,
                flow: FlowState::new(&data.setup.domain, vec![CellState::default(); 5])?,
                soil: SoilState::initialized(&data.setup.land)?,
            },
        )?;
        restored.restore_data(&data)?;
        assert_eq!(restored.ledger().baseflow_in_m3, ledger.baseflow_in_m3);
        assert_eq!(restored.baseflow_storage(), solver.baseflow_storage());
        Ok(())
    }

    #[test]
    fn baseflow_recharges_hillslopes_and_exfiltrates_only_in_valley_mask() -> TestResult {
        let setup = sloped_valley_setup(2e-5, 300.0, 3600.0)?;
        let initial = InitialState {
            time: 0.0,
            flow: FlowState::new(&setup.domain, vec![CellState::default(); 5])?,
            soil: SoilState::initialized(&setup.land)?,
        };
        let bf_config = BaseflowConfig {
            recharge_fraction: 0.80,
            recession_time_s: 1800.0,
            lateral_seepage_m_per_s: 0.5,
            exfiltration_mask: vec![false, false, false, false, true],
            initial_storage_m: None,
        };
        let mut solver =
            Solver::<CpuRuntime>::new(CpuClient::new(CpuDevice::new()), setup, initial)?
                .with_baseflow(bf_config)?;

        solver.advance_to(3600.0, 20_000)?;
        let flow = solver.state()?;
        // Hillslope cells (0..4) must not receive exfiltration and remain dry after rain ends.
        for cell in 0..4 {
            assert!(
                flow.cells()[cell].h < 1e-6,
                "hillslope cell {cell} should stay dry, got h={}",
                flow.cells()[cell].h
            );
        }
        // Valley cell (4) must sustain positive depth from exfiltrated baseflow.
        assert!(
            flow.cells()[4].h > 1e-4,
            "valley cell must receive sustained baseflow, got h={}",
            flow.cells()[4].h
        );
        let step = solver.last_step()?.ok_or("step expected")?;
        for source in step.sources.iter().take(4) {
            assert_eq!(source.baseflow_inflow_depth_m, 0.0);
        }
        assert!(step.sources[4].baseflow_inflow_depth_m > 0.0);
        Ok(())
    }

    #[test]
    fn baseflow_dry_run_is_noop() -> TestResult {
        let setup = sloped_valley_setup(0.0, 300.0, 600.0)?;
        let initial = InitialState {
            time: 0.0,
            flow: FlowState::new(&setup.domain, vec![CellState::default(); 5])?,
            soil: SoilState::initialized(&setup.land)?,
        };
        let bf_config = BaseflowConfig {
            recharge_fraction: 0.75,
            recession_time_s: 600.0,
            lateral_seepage_m_per_s: 0.5,
            exfiltration_mask: vec![false, false, false, false, true],
            initial_storage_m: None,
        };
        let mut solver =
            Solver::<CpuRuntime>::new(CpuClient::new(CpuDevice::new()), setup, initial)?
                .with_baseflow(bf_config)?;

        solver.advance_to(600.0, 5_000)?;
        assert_eq!(solver.ledger().baseflow_in_m3, 0.0);
        assert!(
            solver
                .baseflow_storage()
                .ok_or("baseflow storage present")?
                .iter()
                .all(|&s| s == 0.0)
        );
        assert!(solver.state()?.cells().iter().all(|c| c.h == 0.0));
        Ok(())
    }
}
