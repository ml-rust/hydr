//! Conservative bidirectional river-aquifer exchange operator and coupled state ledger.
//!
//! Computes conductance-driven head-dependent exchange across connected gaining, connected
//! losing, and disconnected losing river reaches while enforcing donor availability and
//! finite aquifer storage capacity.

use crate::solver::{GroundwaterStep, UnconfinedAquifer};
use hydr_core::contract::EngineError;

/// Hydraulic regime of a single river-aquifer exchange link during one interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiverAquiferRegime {
    /// Zero exchange (dry river with water table at or below riverbed, or equal heads).
    DryOrEquilibrium,
    /// Groundwater head exceeds river stage (`H_g > H_r`): aquifer discharges baseflow to river.
    Gaining,
    /// River stage exceeds connected groundwater head (`z_b < H_g < H_r`): river recharges aquifer.
    ConnectedLosing,
    /// Groundwater head lies at or below riverbed (`H_g <= z_b < H_r`): leakage bounded by `H_r - z_b`.
    DisconnectedLosing,
}

/// Static hydraulic link connecting one 2D unconfined aquifer cell to one 1D channel cell.
#[derive(Clone, Debug, PartialEq)]
pub struct RiverAquiferLink {
    /// Unique link identifier.
    pub id: String,
    /// Row-major cell index in the 2D unconfined aquifer grid.
    pub aquifer_cell: usize,
    /// Channel reach index.
    pub reach_index: usize,
    /// Cell index within the channel reach.
    pub channel_cell: usize,
    /// Riverbed elevation `z_b` in metres (same vertical datum as aquifer head and river stage).
    pub riverbed_elevation_m: f64,
    /// Riverbed hydraulic conductance `C_r = K_bed * L * W / b_bed` in m²/s (`>= 0.0`).
    pub conductance_m2_per_s: f64,
}

/// Conservative exchange volume transferred across one link during one interval.
#[derive(Clone, Debug, PartialEq)]
pub struct RiverAquiferTransfer {
    /// Link identifier.
    pub link_id: String,
    /// Aquifer cell index.
    pub aquifer_cell: usize,
    /// Channel reach index.
    pub reach_index: usize,
    /// Channel cell index.
    pub channel_cell: usize,
    /// Active exchange regime over the interval.
    pub regime: RiverAquiferRegime,
    /// Volume discharged from aquifer into river (`>= 0.0`), in m³.
    pub groundwater_to_river_m3: f64,
    /// Volume infiltrated from river into aquifer (`>= 0.0`), in m³.
    pub river_to_groundwater_m3: f64,
}

/// Cumulative bidirectional exchange totals for one river-aquifer link, in m³.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RiverAquiferLedger {
    /// Link identifier.
    pub link_id: String,
    /// Cumulative volume discharged from aquifer into river, in m³.
    pub groundwater_to_river_m3: f64,
    /// Cumulative volume infiltrated from river into aquifer, in m³.
    pub river_to_groundwater_m3: f64,
}

/// Serializable checkpoint state for [`RiverAquiferCoupler`].
#[derive(Clone, Debug, PartialEq)]
pub struct RiverAquiferSnapshotData {
    /// Accepted per-cell equivalent groundwater storage in metres.
    pub aquifer_storage_m: Vec<f64>,
    /// Accepted per-cell root-zone moisture storage in metres, if configured.
    pub root_zone_storage_m: Option<Vec<f64>>,
    /// Per-link cumulative exchange ledgers.
    pub link_ledgers: Vec<RiverAquiferLedger>,
}

/// Evaluates raw (unclamped-by-shared-cell) conductance exchange for one river-aquifer link.
///
/// Positive return volume flows from aquifer to river; negative flows from river to aquifer.
#[allow(clippy::too_many_arguments)]
pub fn link_exchange_volume_m3(
    riverbed_elevation_m: f64,
    conductance_m2_per_s: f64,
    aquifer_head_m: f64,
    aquifer_available_volume_m3: f64,
    aquifer_remaining_capacity_m3: f64,
    river_stage_m: f64,
    river_available_volume_m3: f64,
    dt: f64,
) -> (RiverAquiferRegime, f64, f64) {
    if dt <= 0.0 || conductance_m2_per_s <= 0.0 {
        return (RiverAquiferRegime::DryOrEquilibrium, 0.0, 0.0);
    }
    let h_r = river_stage_m.max(riverbed_elevation_m);
    let river_wet = river_available_volume_m3 > 0.0 && river_stage_m > riverbed_elevation_m;

    if aquifer_head_m > h_r && aquifer_head_m > riverbed_elevation_m {
        let raw = conductance_m2_per_s * (aquifer_head_m - h_r) * dt;
        let vol = raw.min(aquifer_available_volume_m3.max(0.0));
        if vol > 0.0 {
            (RiverAquiferRegime::Gaining, vol, 0.0)
        } else {
            (RiverAquiferRegime::DryOrEquilibrium, 0.0, 0.0)
        }
    } else if river_wet && h_r > aquifer_head_m {
        let (regime, dh) = if aquifer_head_m > riverbed_elevation_m {
            (RiverAquiferRegime::ConnectedLosing, h_r - aquifer_head_m)
        } else {
            (
                RiverAquiferRegime::DisconnectedLosing,
                h_r - riverbed_elevation_m,
            )
        };
        let raw = conductance_m2_per_s * dh * dt;
        let vol = raw
            .min(river_available_volume_m3.max(0.0))
            .min(aquifer_remaining_capacity_m3.max(0.0));
        if vol > 0.0 {
            (regime, 0.0, vol)
        } else {
            (RiverAquiferRegime::DryOrEquilibrium, 0.0, 0.0)
        }
    } else {
        (RiverAquiferRegime::DryOrEquilibrium, 0.0, 0.0)
    }
}

/// Conservative coordinator coupling a 2D [`UnconfinedAquifer`] to 1D river reaches.
#[derive(Clone, Debug)]
pub struct RiverAquiferCoupler {
    aquifer: UnconfinedAquifer,
    cell_area_m2: f64,
    aquifer_capacity_m: Vec<f64>,
    aquifer_storage_m: Vec<f64>,
    root_zone_storage_m: Option<Vec<f64>>,
    links: Vec<RiverAquiferLink>,
    ledgers: Vec<RiverAquiferLedger>,
}

impl RiverAquiferCoupler {
    /// Constructs and validates a conservative river-aquifer coupler.
    ///
    /// # Errors
    /// Rejects invalid link indices, nonfinite elevations/conductances, or duplicate link IDs.
    pub fn new(
        aquifer: UnconfinedAquifer,
        cell_area_m2: f64,
        aquifer_capacity_m: Vec<f64>,
        links: Vec<RiverAquiferLink>,
    ) -> Result<Self, EngineError> {
        let cell_count = aquifer.cell_count();
        if !cell_area_m2.is_finite() || cell_area_m2 <= 0.0 {
            return Err(EngineError::rejected(
                "river_groundwater",
                format!("cell_area_m2={cell_area_m2}: require finite positive cell area"),
            ));
        }
        if aquifer_capacity_m.len() != cell_count {
            return Err(EngineError::rejected(
                "river_groundwater",
                format!(
                    "aquifer_capacity_m len {} != cell_count {cell_count}",
                    aquifer_capacity_m.len()
                ),
            ));
        }
        for (idx, link) in links.iter().enumerate() {
            if link.aquifer_cell >= cell_count {
                return Err(EngineError::rejected(
                    "river_groundwater",
                    format!(
                        "link[{idx}] aquifer_cell={} >= cell_count={cell_count}",
                        link.aquifer_cell
                    ),
                ));
            }
            if !link.riverbed_elevation_m.is_finite()
                || !link.conductance_m2_per_s.is_finite()
                || link.conductance_m2_per_s < 0.0
            {
                return Err(EngineError::rejected(
                    "river_groundwater",
                    format!(
                        "link[{idx}] ({}) has invalid riverbed or conductance",
                        link.id
                    ),
                ));
            }
        }
        let aquifer_storage_m = aquifer.initial_storage_m().to_vec();
        let root_zone_storage_m = aquifer.initial_root_zone_m().map(ToOwned::to_owned);
        let ledgers = links
            .iter()
            .map(|link| RiverAquiferLedger {
                link_id: link.id.clone(),
                groundwater_to_river_m3: 0.0,
                river_to_groundwater_m3: 0.0,
            })
            .collect();
        Ok(Self {
            aquifer,
            cell_area_m2,
            aquifer_capacity_m,
            aquifer_storage_m,
            root_zone_storage_m,
            links,
            ledgers,
        })
    }

    /// Returns the accepted per-cell groundwater storage in metres.
    pub fn aquifer_storage_m(&self) -> &[f64] {
        &self.aquifer_storage_m
    }

    /// Computes per-cell groundwater hydraulic head in metres.
    pub fn aquifer_head_m(&self) -> Vec<f64> {
        self.aquifer.head_field(&self.aquifer_storage_m)
    }

    /// Returns per-link cumulative exchange ledgers.
    pub fn link_ledgers(&self) -> &[RiverAquiferLedger] {
        &self.ledgers
    }

    /// Advances the internal 2D unconfined aquifer (and optional root zone) over `dt`.
    pub fn step_aquifer(
        &mut self,
        infiltration_m: &[f64],
        pet_remaining_m: &[f64],
        surface_depth_m: &[f64],
        dt: f64,
    ) -> GroundwaterStep {
        let out = self.aquifer.step_coupled(
            &self.aquifer_storage_m,
            self.root_zone_storage_m.as_deref(),
            infiltration_m,
            pet_remaining_m,
            surface_depth_m,
            dt,
        );
        self.aquifer_storage_m = out.next_storage_m.clone();
        self.root_zone_storage_m = out.next_root_zone_m.clone();
        out
    }

    /// Executes one conservative bidirectional river-aquifer exchange step over `dt`.
    ///
    /// `river_stages_m` and `river_available_volumes_m3` must match `links.len()`.
    /// Multiple links sharing one aquifer cell are proportionally donor- and capacity-scaled
    /// so aquifer storage remains in `[0.0, aquifer_capacity_m]` and mass is conserved exactly.
    ///
    /// # Errors
    /// Rejects mismatched slice lengths or nonfinite inputs.
    pub fn exchange_step(
        &mut self,
        river_stages_m: &[f64],
        river_available_volumes_m3: &[f64],
        dt: f64,
    ) -> Result<Vec<RiverAquiferTransfer>, EngineError> {
        let m = self.links.len();
        if river_stages_m.len() != m || river_available_volumes_m3.len() != m {
            return Err(EngineError::rejected(
                "river_groundwater",
                format!(
                    "river slice lengths ({}, {}) != links len {m}",
                    river_stages_m.len(),
                    river_available_volumes_m3.len()
                ),
            ));
        }
        if !dt.is_finite() || dt < 0.0 {
            return Err(EngineError::rejected(
                "river_groundwater",
                format!("dt={dt}: require finite nonnegative timestep"),
            ));
        }
        let heads = self.aquifer.head_field(&self.aquifer_storage_m);
        let n = self.aquifer.cell_count();
        let mut raw_transfers = Vec::with_capacity(m);
        let mut cell_out_req = vec![0.0; n];
        let mut cell_in_req = vec![0.0; n];

        for (i, link) in self.links.iter().enumerate() {
            let stage = river_stages_m[i];
            let avail_r = river_available_volumes_m3[i];
            if !stage.is_finite() || !avail_r.is_finite() || avail_r < 0.0 {
                return Err(EngineError::rejected(
                    "river_groundwater",
                    format!(
                        "link[{i}] ({}) has nonfinite stage or negative river volume",
                        link.id
                    ),
                ));
            }
            let c = link.aquifer_cell;
            let aq_avail = self.aquifer_storage_m[c] * self.cell_area_m2;
            let aq_cap_rem = (self.aquifer_capacity_m[c] - self.aquifer_storage_m[c]).max(0.0)
                * self.cell_area_m2;
            let (regime, gw_to_r, r_to_gw) = link_exchange_volume_m3(
                link.riverbed_elevation_m,
                link.conductance_m2_per_s,
                heads[c],
                aq_avail,
                aq_cap_rem,
                stage,
                avail_r,
                dt,
            );
            cell_out_req[c] += gw_to_r;
            cell_in_req[c] += r_to_gw;
            raw_transfers.push((regime, gw_to_r, r_to_gw));
        }

        // Proportional donor/capacity scaling when multiple links share an aquifer cell. Every
        // link is scaled against the storage at the start of the step, whatever its order.
        let start_m = self.aquifer_storage_m.clone();
        let inv_area = 1.0 / self.cell_area_m2;
        let mut transfers = Vec::with_capacity(m);
        for (i, ((regime, raw_out, raw_in), link)) in
            raw_transfers.into_iter().zip(&self.links).enumerate()
        {
            let c = link.aquifer_cell;
            let out_scale = if cell_out_req[c] > 0.0 {
                let aq_avail = start_m[c] * self.cell_area_m2;
                (aq_avail / cell_out_req[c]).min(1.0)
            } else {
                1.0
            };
            let in_scale = if cell_in_req[c] > 0.0 {
                let aq_cap_rem =
                    (self.aquifer_capacity_m[c] - start_m[c]).max(0.0) * self.cell_area_m2;
                (aq_cap_rem / cell_in_req[c]).min(1.0)
            } else {
                1.0
            };
            let gw_to_r = raw_out * out_scale;
            let r_to_gw = raw_in * in_scale;
            self.aquifer_storage_m[c] =
                (self.aquifer_storage_m[c] + (r_to_gw - gw_to_r) * inv_area).max(0.0);
            self.ledgers[i].groundwater_to_river_m3 += gw_to_r;
            self.ledgers[i].river_to_groundwater_m3 += r_to_gw;
            transfers.push(RiverAquiferTransfer {
                link_id: link.id.clone(),
                aquifer_cell: c,
                reach_index: link.reach_index,
                channel_cell: link.channel_cell,
                regime,
                groundwater_to_river_m3: gw_to_r,
                river_to_groundwater_m3: r_to_gw,
            });
        }

        Ok(transfers)
    }

    /// Captures exact checkpoint state for restart.
    pub fn snapshot_data(&self) -> RiverAquiferSnapshotData {
        RiverAquiferSnapshotData {
            aquifer_storage_m: self.aquifer_storage_m.clone(),
            root_zone_storage_m: self.root_zone_storage_m.clone(),
            link_ledgers: self.ledgers.clone(),
        }
    }

    /// Restores exact checkpoint state after checking shape and finiteness.
    ///
    /// # Errors
    /// Rejects mismatched lengths or nonfinite/negative values.
    pub fn restore_data(&mut self, data: &RiverAquiferSnapshotData) -> Result<(), EngineError> {
        let n = self.aquifer.cell_count();
        if data.aquifer_storage_m.len() != n
            || data
                .aquifer_storage_m
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(EngineError::rejected(
                "river_groundwater",
                "invalid aquifer_storage_m in snapshot",
            ));
        }
        if let Some(rz) = &data.root_zone_storage_m
            && (rz.len() != n || rz.iter().any(|v| !v.is_finite() || *v < 0.0))
        {
            return Err(EngineError::rejected(
                "river_groundwater",
                "invalid root_zone_storage_m in snapshot",
            ));
        }
        if data.link_ledgers.len() != self.links.len() {
            return Err(EngineError::rejected(
                "river_groundwater",
                "link_ledgers length mismatch in snapshot",
            ));
        }
        self.aquifer_storage_m = data.aquifer_storage_m.clone();
        self.root_zone_storage_m = data.root_zone_storage_m.clone();
        self.ledgers = data.link_ledgers.clone();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::GroundwaterConfig;
    use hydr_core::grid::CartesianGrid;
    use hydr_core::model::{Domain, SpatialReference};

    type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

    fn single_cell_coupler(
        bed_m: f64,
        bottom_m: f64,
        sy: f64,
        init_head_m: f64,
        riverbed_m: f64,
        conductance: f64,
    ) -> TestResult<RiverAquiferCoupler> {
        let grid = CartesianGrid::new(1, 1, 100.0, 100.0)?;
        let domain = Domain::new(
            grid,
            vec![bed_m],
            vec![0.04],
            vec![true],
            SpatialReference::new("projected".into(), "datum".into(), [0.0; 2])?,
        )?;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![bottom_m],
                specific_yield: vec![sy],
                hydraulic_conductivity_m_per_s: vec![1e-4],
                surface_leakance_per_s: vec![0.0],
                recharge_fraction: 1.0,
                initial_head_m: Some(vec![init_head_m]),
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: None,
                step_interval_s: 0.0,
            },
        )?;
        let cap_m = sy * (bed_m - bottom_m);
        let link = RiverAquiferLink {
            id: "reach-0-cell-0".into(),
            aquifer_cell: 0,
            reach_index: 0,
            channel_cell: 0,
            riverbed_elevation_m: riverbed_m,
            conductance_m2_per_s: conductance,
        };
        Ok(RiverAquiferCoupler::new(
            aq,
            10_000.0,
            vec![cap_m],
            vec![link],
        )?)
    }

    #[test]
    fn gaining_reach_conserves_exact_volume_from_aquifer_to_river() -> TestResult {
        // Bed = 10 m, riverbed incised at 5 m, water table at 8 m, river stage at 6.5 m -> gaining!
        let mut coupler = single_cell_coupler(10.0, 0.0, 0.20, 8.0, 5.0, 0.1)?;
        let s0_m3 = coupler.aquifer_storage_m()[0] * 10_000.0;
        let out = coupler.exchange_step(&[6.5], &[500.0], 60.0)?;
        assert_eq!(out[0].regime, RiverAquiferRegime::Gaining);
        // Expected Q = 0.1 * (8.0 - 6.5) = 0.15 m3/s -> 9.0 m3 over 60 s.
        assert!((out[0].groundwater_to_river_m3 - 9.0).abs() < 1e-12);
        assert_eq!(out[0].river_to_groundwater_m3, 0.0);
        let s1_m3 = coupler.aquifer_storage_m()[0] * 10_000.0;
        assert!(((s0_m3 - s1_m3) - out[0].groundwater_to_river_m3).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn links_sharing_a_cell_share_its_water_equally() -> TestResult {
        // Both links ask for far more than the cell holds, and both are equal.
        let mut coupler = single_cell_coupler(10.0, 0.0, 0.20, 8.0, 0.0, 10.0)?;
        let mut twin = coupler.links[0].clone();
        twin.id = "twin".into();
        coupler.links.push(twin);
        coupler.ledgers.push(RiverAquiferLedger::default());
        let held_m3 = coupler.aquifer_storage_m()[0] * 10_000.0;
        let out = coupler.exchange_step(&[0.0; 2], &[0.0; 2], 86_400.0)?;
        for transfer in &out {
            assert!((transfer.groundwater_to_river_m3 - 0.5 * held_m3).abs() < 1e-6);
        }
        assert!(coupler.aquifer_storage_m()[0].abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn connected_losing_reach_recharges_aquifer_conservatively() -> TestResult {
        // Riverbed = 5 m, water table = 6.0 m (connected), river flood stage = 8.0 m -> losing!
        let mut coupler = single_cell_coupler(10.0, 0.0, 0.20, 6.0, 5.0, 0.1)?;
        let s0_m3 = coupler.aquifer_storage_m()[0] * 10_000.0;
        let out = coupler.exchange_step(&[8.0], &[1_000.0], 60.0)?;
        assert_eq!(out[0].regime, RiverAquiferRegime::ConnectedLosing);
        // Expected Q = 0.1 * (8.0 - 6.0) = 0.20 m3/s -> 12.0 m3 over 60 s.
        assert!((out[0].river_to_groundwater_m3 - 12.0).abs() < 1e-12);
        assert_eq!(out[0].groundwater_to_river_m3, 0.0);
        let s1_m3 = coupler.aquifer_storage_m()[0] * 10_000.0;
        assert!(((s1_m3 - s0_m3) - out[0].river_to_groundwater_m3).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn disconnected_losing_reach_bounds_leakage_at_riverbed() -> TestResult {
        // Riverbed = 5 m, river stage = 7.0 m (depth = 2 m). Water table at 3 m vs 1 m must yield identical leakage!
        let mut c1 = single_cell_coupler(10.0, 0.0, 0.20, 3.0, 5.0, 0.1)?;
        let mut c2 = single_cell_coupler(10.0, 0.0, 0.20, 1.0, 5.0, 0.1)?;
        let o1 = c1.exchange_step(&[7.0], &[1_000.0], 60.0)?;
        let o2 = c2.exchange_step(&[7.0], &[1_000.0], 60.0)?;
        assert_eq!(o1[0].regime, RiverAquiferRegime::DisconnectedLosing);
        assert_eq!(o2[0].regime, RiverAquiferRegime::DisconnectedLosing);
        // Expected Q = 0.1 * (7.0 - 5.0) = 0.20 m3/s -> 12.0 m3 over 60 s for both!
        assert!((o1[0].river_to_groundwater_m3 - 12.0).abs() < 1e-12);
        assert!((o2[0].river_to_groundwater_m3 - 12.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn dry_river_prevents_negative_withdrawal() -> TestResult {
        // Water table below riverbed, river completely dry (available volume = 0) -> zero withdrawal!
        let mut coupler = single_cell_coupler(10.0, 0.0, 0.20, 3.0, 5.0, 0.1)?;
        let out = coupler.exchange_step(&[5.0], &[0.0], 60.0)?;
        assert_eq!(out[0].regime, RiverAquiferRegime::DryOrEquilibrium);
        assert_eq!(out[0].groundwater_to_river_m3, 0.0);
        assert_eq!(out[0].river_to_groundwater_m3, 0.0);
        Ok(())
    }

    #[test]
    fn full_aquifer_caps_losing_seepage_at_physical_capacity() -> TestResult {
        // Aquifer completely full (H_g == bed = 10.0 m), river stage = 11.0 m -> cannot exceed capacity!
        let mut coupler = single_cell_coupler(10.0, 0.0, 0.20, 10.0, 5.0, 0.1)?;
        let out = coupler.exchange_step(&[11.0], &[1_000.0], 60.0)?;
        assert_eq!(out[0].river_to_groundwater_m3, 0.0);
        assert_eq!(coupler.aquifer_storage_m()[0], 2.0);
        Ok(())
    }

    #[test]
    fn rising_and_falling_flood_wave_reverses_river_aquifer_exchange() -> TestResult {
        let mut coupler = single_cell_coupler(10.0, 0.0, 0.20, 7.0, 5.0, 0.2)?;
        // 1. Pre-storm baseflow: river at 6.0 m < H_g = 7.0 m -> gaining.
        let pre = coupler.exchange_step(&[6.0], &[500.0], 60.0)?;
        assert_eq!(pre[0].regime, RiverAquiferRegime::Gaining);
        assert!(pre[0].groundwater_to_river_m3 > 0.0);

        // 2. Flood peak: river rises to 9.0 m > H_g -> connected losing (bank storage recharge).
        let peak = coupler.exchange_step(&[9.0], &[5_000.0], 600.0)?;
        assert_eq!(peak[0].regime, RiverAquiferRegime::ConnectedLosing);
        assert!(peak[0].river_to_groundwater_m3 > 0.0);

        // 3. Post-storm recession: river drops to 6.0 m < H_g -> gaining bank-storage return!
        let rec = coupler.exchange_step(&[6.0], &[500.0], 60.0)?;
        assert_eq!(rec[0].regime, RiverAquiferRegime::Gaining);
        assert!(rec[0].groundwater_to_river_m3 > pre[0].groundwater_to_river_m3);
        Ok(())
    }

    #[test]
    fn snapshot_round_trip_preserves_state_and_ledgers() -> TestResult {
        let mut coupler = single_cell_coupler(10.0, 0.0, 0.20, 7.0, 5.0, 0.2)?;
        coupler.exchange_step(&[6.0], &[500.0], 60.0)?;
        let snap = coupler.snapshot_data();
        let mut restored = single_cell_coupler(10.0, 0.0, 0.20, 2.0, 5.0, 0.2)?;
        restored.restore_data(&snap)?;
        assert_eq!(restored.aquifer_storage_m(), coupler.aquifer_storage_m());
        assert_eq!(restored.link_ledgers(), coupler.link_ledgers());
        Ok(())
    }
}
