//! Conservative 2D unconfined Darcy aquifer and head-dependent surface exchange.
//!
//! Represents shallow unconfined groundwater via per-cell hydraulic head:
//!   `H_g = z_bottom + S_g / S_y`
//! where `S_g` is equivalent water storage depth (`m`) and `S_y` is specific yield (`(0, 1]`).
//!
//! Lateral groundwater transport uses conservative 4-face finite-volume Darcy exchange
//! (`Q_ij = C_ij * (H_i - H_j)`) with harmonic-mean hydraulic conductivity and upstream-weighted
//! saturated thickness (Dupuit-Forchheimer). Surface-groundwater exchange is head-dependent:
//! groundwater exfiltrates only where `H_g > max(z_s, H_surface)`, and optionally accepts
//! losing-reach seepage when `H_surface > H_g`.

use crate::contract::EngineError;
use crate::model::Domain;

/// Configuration for an optional unsaturated root-zone water balance
/// coupled between surface Green-Ampt infiltration and the unconfined Darcy aquifer.
#[derive(Clone, Debug, PartialEq)]
pub struct RootZoneConfig {
    /// Active root-zone thickness per cell in metres (`> 0.0`).
    pub root_depth_m: Vec<f64>,
    /// Saturated volumetric porosity per cell in `(0.0, 1.0]`.
    pub porosity: Vec<f64>,
    /// Volumetric field capacity per cell in `(0.0, porosity]`; moisture above this percolates by gravity.
    pub field_capacity: Vec<f64>,
    /// Volumetric wilting point per cell in `[0.0, field_capacity)`; root-zone ET stops at this floor.
    pub wilting_point: Vec<f64>,
    /// Vertical unsaturated percolation conductivity per cell in m/s (`>= 0.0`).
    pub percolation_k_m_per_s: Vec<f64>,
    /// Power-law saturation exponent `n` (`>= 1.0`) in `K_eff = K_v * S_e^n` (`1.0` = linear, `2.0` = quadratic).
    pub percolation_exponent: f64,
    /// Optional initial root-zone water depth per cell in metres (`[0.0, porosity * root_depth]`).
    /// Defaults to field capacity (`field_capacity * root_depth`) when `None`.
    pub initial_moisture_m: Option<Vec<f64>>,
}

/// Configuration for an opt-in 2D unconfined Darcy groundwater aquifer.
#[derive(Clone, Debug, PartialEq)]
pub struct GroundwaterConfig {
    /// Aquifer bottom elevation per cell in metres (`z_bottom[i] < bed[i]` on active cells).
    pub aquifer_bottom_m: Vec<f64>,
    /// Specific yield per cell in `(0.0, 1.0]` (drainable porosity, e.g. `0.15`).
    pub specific_yield: Vec<f64>,
    /// Saturated lateral hydraulic conductivity per cell in m/s (`>= 0.0`).
    pub hydraulic_conductivity_m_per_s: Vec<f64>,
    /// Vertical surface-aquifer leakance (`K_bed / b_bed`) per cell in `1/s` (`>= 0.0`).
    pub surface_leakance_per_s: Vec<f64>,
    /// Fraction of surface infiltration entering groundwater recharge when `root_zone` is `None`, in `[0.0, 1.0]`.
    /// Ignored when `root_zone` is `Some` (gravity percolation from the root zone supplies recharge).
    pub recharge_fraction: f64,
    /// Optional initial groundwater head per cell in metres (`>= aquifer_bottom_m[i]`).
    /// Defaults to `aquifer_bottom_m` (empty aquifer) when `None`.
    pub initial_head_m: Option<Vec<f64>>,
    /// Optional per-cell Dirichlet constant-head boundary in metres (`>= aquifer_bottom_m[i]`).
    pub constant_head_m: Option<Vec<Option<f64>>>,
    /// When `true`, surface water with `H_surface > H_g` seeps into the aquifer (bank storage / losing reach).
    /// Leave `false` when Green-Ampt already handles vertical surface infiltration to avoid double-counting.
    pub allow_losing_seepage: bool,
    /// Optional unsaturated root-zone storage, ET depletion, and gravity percolation layer.
    pub root_zone: Option<RootZoneConfig>,
    /// Optional multirate update interval in seconds (`>= 0.0`; `0.0` = tightly coupled every surface step).
    pub step_interval_s: f64,
}

/// Outcome of one conservative groundwater step over `dt`.
#[derive(Clone, Debug, PartialEq)]
pub struct GroundwaterStep {
    /// Updated equivalent groundwater storage depth per cell in metres (`>= 0.0`).
    pub next_storage_m: Vec<f64>,
    /// Updated root-zone moisture depth per cell in metres (`Some` when root zone is attached).
    pub next_root_zone_m: Option<Vec<f64>>,
    /// Exfiltrated depth added to the 2D surface per cell in metres (`>= 0.0`).
    pub exfiltrated_m: Vec<f64>,
    /// Losing-reach seepage depth removed from the 2D surface per cell in metres (`>= 0.0`).
    pub infiltrated_from_surface_m: Vec<f64>,
    /// Total root-zone evapotranspiration removed from unsaturated soil over `dt`, in m³.
    pub root_zone_et_volume_m3: f64,
    /// Net lateral volume entering the aquifer across constant-head boundaries, in m³.
    pub boundary_net_volume_m3: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct InteriorFace {
    left: usize,
    right: usize,
    /// Harmonic-mean `K * (face_width / center_distance)` in `m/s` (multiply by upstream `b` for conductance `m²/s`).
    k_geom: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct RootZoneModel {
    /// Maximum root-zone storage `porosity * root_depth_m` per cell in metres.
    max_storage_m: Vec<f64>,
    /// Field capacity storage `field_capacity * root_depth_m` per cell in metres.
    field_capacity_m: Vec<f64>,
    /// Wilting point storage `wilting_point * root_depth_m` per cell in metres.
    wilting_point_m: Vec<f64>,
    /// Saturated vertical percolation conductivity `K_v` per cell in m/s.
    percolation_k_m_per_s: Vec<f64>,
    /// Power-law saturation exponent `n >= 1.0` for `K_eff = K_v * S_e^n`.
    percolation_exponent: f64,
    /// Validated initial root-zone moisture depth per cell in metres.
    initial_moisture_m: Vec<f64>,
}

/// Precomputed 2D unconfined Darcy aquifer over a [`Domain`].
#[derive(Clone, Debug, PartialEq)]
pub struct UnconfinedAquifer {
    cell_count: usize,
    cell_area_m2: f64,
    active: Vec<bool>,
    surface_bed_m: Vec<f64>,
    aquifer_bottom_m: Vec<f64>,
    thickness_m: Vec<f64>,
    specific_yield: Vec<f64>,
    surface_leakance_per_s: Vec<f64>,
    recharge_fraction: f64,
    constant_head_m: Vec<Option<f64>>,
    allow_losing_seepage: bool,
    step_interval_s: f64,
    faces: Vec<InteriorFace>,
    initial_storage_m: Vec<f64>,
    root_zone: Option<RootZoneModel>,
}

impl UnconfinedAquifer {
    /// Builds and checks a 2D unconfined Darcy aquifer for `domain`.
    ///
    /// # Errors
    /// Rejects invalid parameters, mismatched lengths, nonfinite values, or `aquifer_bottom_m >= bed`.
    pub fn new(domain: &Domain, config: GroundwaterConfig) -> Result<Self, EngineError> {
        let cell_count = domain.grid().cell_count();
        let (nx, ny) = domain.grid().dimensions();
        let (dx, dy) = domain.grid().spacing();
        let cell_area_m2 = domain.grid().cell_area();
        let active = domain.active().to_vec();
        let surface_bed_m = domain.bed().to_vec();

        if !config.recharge_fraction.is_finite() || !(0.0..=1.0).contains(&config.recharge_fraction)
        {
            return Err(EngineError::rejected(
                "groundwater",
                format!(
                    "recharge_fraction={}: supply a finite fraction in [0.0, 1.0]",
                    config.recharge_fraction
                ),
            ));
        }
        for (name, len) in [
            ("aquifer_bottom_m", config.aquifer_bottom_m.len()),
            ("specific_yield", config.specific_yield.len()),
            (
                "hydraulic_conductivity_m_per_s",
                config.hydraulic_conductivity_m_per_s.len(),
            ),
            (
                "surface_leakance_per_s",
                config.surface_leakance_per_s.len(),
            ),
        ] {
            if len != cell_count {
                return Err(EngineError::rejected(
                    "groundwater",
                    format!("{name} len {len} != cell_count {cell_count}"),
                ));
            }
        }

        let mut thickness_m = vec![0.0; cell_count];
        for i in 0..cell_count {
            if !active[i] {
                continue;
            }
            let zb = config.aquifer_bottom_m[i];
            let zs = surface_bed_m[i];
            if !zb.is_finite() || zb >= zs {
                return Err(EngineError::rejected(
                    "groundwater",
                    format!(
                        "cell={i}, aquifer_bottom_m={zb}, bed={zs}: require aquifer_bottom_m < bed"
                    ),
                ));
            }
            thickness_m[i] = zs - zb;
            let sy = config.specific_yield[i];
            if !sy.is_finite() || sy <= 0.0 || sy > 1.0 {
                return Err(EngineError::rejected(
                    "groundwater",
                    format!("cell={i}, specific_yield={sy}: supply finite value in (0.0, 1.0]"),
                ));
            }
            let k = config.hydraulic_conductivity_m_per_s[i];
            if !k.is_finite() || k < 0.0 {
                return Err(EngineError::rejected(
                    "groundwater",
                    format!(
                        "cell={i}, hydraulic_conductivity_m_per_s={k}: supply finite nonnegative value"
                    ),
                ));
            }
            let leak = config.surface_leakance_per_s[i];
            if !leak.is_finite() || leak < 0.0 {
                return Err(EngineError::rejected(
                    "groundwater",
                    format!(
                        "cell={i}, surface_leakance_per_s={leak}: supply finite nonnegative value"
                    ),
                ));
            }
        }

        let constant_head_m = match config.constant_head_m {
            Some(ch) => {
                if ch.len() != cell_count {
                    return Err(EngineError::rejected(
                        "groundwater",
                        format!(
                            "constant_head_m len {} != cell_count {cell_count}",
                            ch.len()
                        ),
                    ));
                }
                for (i, &opt) in ch.iter().enumerate() {
                    if let Some(h) = opt {
                        if !active[i] {
                            return Err(EngineError::rejected(
                                "groundwater",
                                format!("cell={i}: inactive cell cannot hold constant head"),
                            ));
                        }
                        if !h.is_finite() || h < config.aquifer_bottom_m[i] {
                            return Err(EngineError::rejected(
                                "groundwater",
                                format!(
                                    "cell={i}, constant_head_m={h}, bottom={}: require head >= bottom",
                                    config.aquifer_bottom_m[i]
                                ),
                            ));
                        }
                    }
                }
                ch
            }
            None => vec![None; cell_count],
        };

        let mut initial_storage_m = vec![0.0; cell_count];
        match config.initial_head_m {
            Some(heads) => {
                if heads.len() != cell_count {
                    return Err(EngineError::rejected(
                        "groundwater",
                        format!(
                            "initial_head_m len {} != cell_count {cell_count}",
                            heads.len()
                        ),
                    ));
                }
                for i in 0..cell_count {
                    if !active[i] {
                        continue;
                    }
                    let h = constant_head_m[i].unwrap_or(heads[i]);
                    let zb = config.aquifer_bottom_m[i];
                    if !h.is_finite() || h < zb {
                        return Err(EngineError::rejected(
                            "groundwater",
                            format!(
                                "cell={i}, initial_head_m={h}, bottom={zb}: require head >= bottom"
                            ),
                        ));
                    }
                    initial_storage_m[i] = config.specific_yield[i] * (h - zb);
                }
            }
            None => {
                for i in 0..cell_count {
                    if active[i]
                        && let Some(h) = constant_head_m[i]
                    {
                        initial_storage_m[i] =
                            config.specific_yield[i] * (h - config.aquifer_bottom_m[i]);
                    }
                }
            }
        }

        // Precompute interior active faces with harmonic-mean K * (width / distance).
        let mut faces = Vec::with_capacity(2 * cell_count);
        for row in 0..ny {
            for col in 0..nx {
                let left = row * nx + col;
                if !active[left] {
                    continue;
                }
                let kl = config.hydraulic_conductivity_m_per_s[left];
                if col + 1 < nx {
                    let right = row * nx + (col + 1);
                    if active[right] {
                        let kr = config.hydraulic_conductivity_m_per_s[right];
                        if kl > 0.0 && kr > 0.0 {
                            let k_harm = 2.0 * kl * kr / (kl + kr);
                            faces.push(InteriorFace {
                                left,
                                right,
                                k_geom: k_harm * (dy / dx),
                            });
                        }
                    }
                }
                if row + 1 < ny {
                    let right = (row + 1) * nx + col;
                    if active[right] {
                        let kr = config.hydraulic_conductivity_m_per_s[right];
                        if kl > 0.0 && kr > 0.0 {
                            let k_harm = 2.0 * kl * kr / (kl + kr);
                            faces.push(InteriorFace {
                                left,
                                right,
                                k_geom: k_harm * (dx / dy),
                            });
                        }
                    }
                }
            }
        }

        if !config.step_interval_s.is_finite() || config.step_interval_s < 0.0 {
            return Err(EngineError::rejected(
                "groundwater",
                format!(
                    "step_interval_s={}: supply a finite nonnegative interval",
                    config.step_interval_s
                ),
            ));
        }
        let root_zone = match config.root_zone {
            Some(rz) => {
                if !rz.percolation_exponent.is_finite() || rz.percolation_exponent < 1.0 {
                    return Err(EngineError::rejected(
                        "root_zone",
                        format!(
                            "percolation_exponent={}: supply a finite exponent >= 1.0",
                            rz.percolation_exponent
                        ),
                    ));
                }
                for (name, len) in [
                    ("root_depth_m", rz.root_depth_m.len()),
                    ("porosity", rz.porosity.len()),
                    ("field_capacity", rz.field_capacity.len()),
                    ("wilting_point", rz.wilting_point.len()),
                    ("percolation_k_m_per_s", rz.percolation_k_m_per_s.len()),
                ] {
                    if len != cell_count {
                        return Err(EngineError::rejected(
                            "root_zone",
                            format!("{name} len {len} != cell_count {cell_count}"),
                        ));
                    }
                }
                if let Some(init) = &rz.initial_moisture_m
                    && init.len() != cell_count
                {
                    return Err(EngineError::rejected(
                        "root_zone",
                        format!(
                            "initial_moisture_m len {} != cell_count {cell_count}",
                            init.len()
                        ),
                    ));
                }
                let mut max_storage_m = vec![0.0; cell_count];
                let mut field_capacity_m = vec![0.0; cell_count];
                let mut wilting_point_m = vec![0.0; cell_count];
                let mut percolation_k_m_per_s = vec![0.0; cell_count];
                let mut initial_moisture_m = vec![0.0; cell_count];
                for i in 0..cell_count {
                    if !active[i] {
                        continue;
                    }
                    let d = rz.root_depth_m[i];
                    let por = rz.porosity[i];
                    let fc = rz.field_capacity[i];
                    let wp = rz.wilting_point[i];
                    let kv = rz.percolation_k_m_per_s[i];
                    if !d.is_finite() || d <= 0.0 {
                        return Err(EngineError::rejected(
                            "root_zone",
                            format!("cell={i}, root_depth_m={d}: require positive depth"),
                        ));
                    }
                    if !por.is_finite() || por <= 0.0 || por > 1.0 {
                        return Err(EngineError::rejected(
                            "root_zone",
                            format!("cell={i}, porosity={por}: require value in (0.0, 1.0]"),
                        ));
                    }
                    if !fc.is_finite() || fc <= 0.0 || fc > por {
                        return Err(EngineError::rejected(
                            "root_zone",
                            format!(
                                "cell={i}, field_capacity={fc}, porosity={por}: require 0 < fc <= porosity"
                            ),
                        ));
                    }
                    if !wp.is_finite() || wp < 0.0 || wp >= fc {
                        return Err(EngineError::rejected(
                            "root_zone",
                            format!(
                                "cell={i}, wilting_point={wp}, field_capacity={fc}: require 0 <= wp < fc"
                            ),
                        ));
                    }
                    if !kv.is_finite() || kv < 0.0 {
                        return Err(EngineError::rejected(
                            "root_zone",
                            format!(
                                "cell={i}, percolation_k_m_per_s={kv}: require finite nonnegative conductivity"
                            ),
                        ));
                    }
                    let s_max = por * d;
                    let s_fc = fc * d;
                    let s_wp = wp * d;
                    let init_m = match &rz.initial_moisture_m {
                        Some(v) => v[i],
                        None => s_fc,
                    };
                    if !init_m.is_finite() || init_m < 0.0 || init_m > s_max + 1e-12 {
                        return Err(EngineError::rejected(
                            "root_zone",
                            format!(
                                "cell={i}, initial_moisture_m={init_m}, max={s_max}: require 0 <= moisture <= max"
                            ),
                        ));
                    }
                    max_storage_m[i] = s_max;
                    field_capacity_m[i] = s_fc;
                    wilting_point_m[i] = s_wp;
                    percolation_k_m_per_s[i] = kv;
                    initial_moisture_m[i] = init_m.min(s_max);
                }
                Some(RootZoneModel {
                    max_storage_m,
                    field_capacity_m,
                    wilting_point_m,
                    percolation_k_m_per_s,
                    percolation_exponent: rz.percolation_exponent,
                    initial_moisture_m,
                })
            }
            None => None,
        };

        Ok(Self {
            cell_count,
            cell_area_m2,
            active,
            surface_bed_m,
            aquifer_bottom_m: config.aquifer_bottom_m,
            thickness_m,
            specific_yield: config.specific_yield,
            surface_leakance_per_s: config.surface_leakance_per_s,
            recharge_fraction: config.recharge_fraction,
            constant_head_m,
            allow_losing_seepage: config.allow_losing_seepage,
            step_interval_s: config.step_interval_s,
            faces,
            initial_storage_m,
            root_zone,
        })
    }

    /// Returns the configured multirate groundwater interval in seconds (`0.0` = tightly coupled).
    pub fn step_interval_s(&self) -> f64 {
        self.step_interval_s
    }

    /// Returns the number of grid cells.
    pub fn cell_count(&self) -> usize {
        self.cell_count
    }

    /// Returns the validated initial equivalent groundwater storage per cell in metres.
    pub fn initial_storage_m(&self) -> &[f64] {
        &self.initial_storage_m
    }

    /// Returns the validated initial root-zone moisture depth per cell in metres, if configured.
    pub fn initial_root_zone_m(&self) -> Option<&[f64]> {
        self.root_zone
            .as_ref()
            .map(|rz| rz.initial_moisture_m.as_slice())
    }

    /// Computes per-cell groundwater hydraulic head `H_g = z_bottom + S_g / S_y` in metres.
    pub fn head_field(&self, storage_m: &[f64]) -> Vec<f64> {
        debug_assert_eq!(storage_m.len(), self.cell_count);
        (0..self.cell_count)
            .map(|i| {
                if !self.active[i] {
                    self.surface_bed_m[i]
                } else {
                    self.aquifer_bottom_m[i] + storage_m[i] / self.specific_yield[i]
                }
            })
            .collect()
    }

    /// Runs an independent subsurface-only spin-up over a sequence of forcing intervals.
    ///
    /// Each slice in `infiltration_series_m` and `pet_series_m` has length `cell_count` and
    /// gives total infiltration and potential ET depths (`m`) over one interval of duration
    /// `interval_dt_s` (e.g. `3600.0` for hourly or `86400.0` for daily spin-up). Exfiltrated
    /// water leaves the subsurface domain as drained valley baseflow (assumed evacuated by rivers).
    /// Returns `(final_head_m, final_root_zone_m)` ready to seed a coupled hydraulic simulation.
    ///
    /// # Errors
    /// Rejects mismatched series lengths, mismatched cell counts, or nonpositive `interval_dt_s`.
    pub fn spin_up(
        &self,
        infiltration_series_m: &[Vec<f64>],
        pet_series_m: &[Vec<f64>],
        interval_dt_s: f64,
    ) -> Result<(Vec<f64>, Option<Vec<f64>>), EngineError> {
        if infiltration_series_m.len() != pet_series_m.len() {
            return Err(EngineError::rejected(
                "groundwater spin_up",
                format!(
                    "infiltration steps ({}) != pet steps ({})",
                    infiltration_series_m.len(),
                    pet_series_m.len()
                ),
            ));
        }
        if !interval_dt_s.is_finite() || interval_dt_s <= 0.0 {
            return Err(EngineError::rejected(
                "groundwater spin_up",
                format!("interval_dt_s={interval_dt_s}: require finite positive interval"),
            ));
        }
        let mut storage = self.initial_storage_m.clone();
        let mut root_zone = self.initial_root_zone_m().map(ToOwned::to_owned);
        let zero_surf = vec![0.0; self.cell_count];
        for (step_idx, (infil, pet)) in infiltration_series_m.iter().zip(pet_series_m).enumerate() {
            if infil.len() != self.cell_count || pet.len() != self.cell_count {
                return Err(EngineError::rejected(
                    "groundwater spin_up",
                    format!(
                        "step {step_idx}: lengths ({}, {}) != cell_count {}",
                        infil.len(),
                        pet.len(),
                        self.cell_count
                    ),
                ));
            }
            let out = self.step_coupled(
                &storage,
                root_zone.as_deref(),
                infil,
                pet,
                &zero_surf,
                interval_dt_s,
            );
            storage = out.next_storage_m;
            root_zone = out.next_root_zone_m;
        }
        Ok((self.head_field(&storage), root_zone))
    }

    /// Advances the unconfined aquifer over `dt` (seconds) given per-cell surface infiltration
    /// depths (`m`) and post-transport surface water depths (`m`), without root-zone PET forcing.
    pub fn step(
        &self,
        current_storage_m: &[f64],
        infiltration_m: &[f64],
        surface_depth_m: &[f64],
        dt: f64,
    ) -> GroundwaterStep {
        let zero_pet = vec![0.0; self.cell_count];
        self.step_coupled(
            current_storage_m,
            self.initial_root_zone_m(),
            infiltration_m,
            &zero_pet,
            surface_depth_m,
            dt,
        )
    }

    /// Advances the coupled root-zone + unconfined Darcy aquifer over `dt` (seconds).
    ///
    /// `pet_remaining_m` is atmospheric potential evapotranspiration remaining after surface
    /// evaporation over `dt`, in metres. Conserves total mass across root zone, aquifer,
    /// surface exchange, and constant-head boundaries to floating-point precision.
    pub fn step_coupled(
        &self,
        current_storage_m: &[f64],
        current_root_zone_m: Option<&[f64]>,
        infiltration_m: &[f64],
        pet_remaining_m: &[f64],
        surface_depth_m: &[f64],
        dt: f64,
    ) -> GroundwaterStep {
        debug_assert_eq!(current_storage_m.len(), self.cell_count);
        debug_assert_eq!(infiltration_m.len(), self.cell_count);
        debug_assert_eq!(pet_remaining_m.len(), self.cell_count);
        debug_assert_eq!(surface_depth_m.len(), self.cell_count);

        let mut storage = vec![0.0; self.cell_count];
        let mut exfil = vec![0.0; self.cell_count];
        let mut infil_surf = vec![0.0; self.cell_count];
        let mut root_zone_et_volume_m3 = 0.0;

        // 0. Optional root-zone water balance (infiltration -> ET depletion -> gravity percolation).
        let (next_root_zone_m, recharge_m) = if let Some(rz) = &self.root_zone {
            let prev_rz = current_root_zone_m.unwrap_or(&rz.initial_moisture_m);
            debug_assert_eq!(prev_rz.len(), self.cell_count);
            let mut next_rz = vec![0.0; self.cell_count];
            let mut recharge = vec![0.0; self.cell_count];
            for i in 0..self.cell_count {
                if !self.active[i] {
                    continue;
                }
                let mut s_rz = prev_rz[i] + infiltration_m[i].max(0.0);
                let aq_cap_m = self.specific_yield[i] * self.thickness_m[i];
                let mut aq_avail = if self.constant_head_m[i].is_some() {
                    f64::INFINITY
                } else {
                    (aq_cap_m - current_storage_m[i]).max(0.0)
                };
                let mut perc = 0.0;
                // Saturation excess above root-zone porosity enters lower layer up to its remaining
                // capacity; any excess when both layers are full returns immediately to the surface.
                if s_rz > rz.max_storage_m[i] {
                    let excess = s_rz - rz.max_storage_m[i];
                    s_rz = rz.max_storage_m[i];
                    let to_aq = excess.min(aq_avail);
                    perc += to_aq;
                    aq_avail -= to_aq;
                    let surface_return = excess - to_aq;
                    if surface_return > 0.0 {
                        exfil[i] += surface_return;
                    }
                }
                if dt > 0.0 {
                    // Linear moisture-stress root-zone ET between wilting point and field capacity.
                    let pet = pet_remaining_m[i].max(0.0);
                    let paw = (s_rz - rz.wilting_point_m[i]).max(0.0);
                    if pet > 0.0 && paw > 0.0 {
                        let span = (rz.field_capacity_m[i] - rz.wilting_point_m[i]).max(1e-9);
                        let stress = (paw / span).clamp(0.0, 1.0);
                        let et = (pet * stress).min(paw);
                        s_rz -= et;
                        root_zone_et_volume_m3 += et * self.cell_area_m2;
                    }
                    // Power-law saturation-dependent percolation K_eff = K_v * S_e^n,
                    // bounded by both drainable root-zone water and remaining lower-aquifer capacity.
                    let drainable = (s_rz - rz.field_capacity_m[i]).max(0.0);
                    let kv = rz.percolation_k_m_per_s[i];
                    if drainable > 0.0 && kv > 0.0 && aq_avail > 0.0 {
                        let drain_cap = (rz.max_storage_m[i] - rz.field_capacity_m[i]).max(1e-9);
                        let s_e = (drainable / drain_cap).clamp(0.0, 1.0);
                        let k_eff = kv * s_e.powf(rz.percolation_exponent);
                        let grav = (k_eff * dt).min(drainable).min(aq_avail);
                        s_rz -= grav;
                        perc += grav;
                    }
                }
                next_rz[i] = s_rz.max(0.0);
                recharge[i] = perc;
            }
            (Some(next_rz), recharge)
        } else {
            let mut recharge = vec![0.0; self.cell_count];
            for i in 0..self.cell_count {
                if self.active[i] && self.recharge_fraction > 0.0 && infiltration_m[i] > 0.0 {
                    recharge[i] = self.recharge_fraction * infiltration_m[i];
                }
            }
            (None, recharge)
        };

        for i in 0..self.cell_count {
            if !self.active[i] {
                continue;
            }
            if let Some(h_fix) = self.constant_head_m[i] {
                storage[i] = self.specific_yield[i] * (h_fix - self.aquifer_bottom_m[i]);
            } else {
                storage[i] = current_storage_m[i] + recharge_m[i];
            }
        }

        if dt <= 0.0 {
            return GroundwaterStep {
                next_storage_m: storage,
                next_root_zone_m,
                exfiltrated_m: exfil,
                infiltrated_from_surface_m: infil_surf,
                root_zone_et_volume_m3,
                boundary_net_volume_m3: 0.0,
            };
        }

        // 1. Conservative lateral Darcy transport with automatic stability substepping.
        let mut boundary_net_volume_m3 = 0.0;
        if !self.faces.is_empty() {
            // Compute conservative stability bound using maximum possible transmissivity (full thickness).
            let mut max_rate = vec![0.0; self.cell_count];
            for face in &self.faces {
                let b_max = self.thickness_m[face.left].max(self.thickness_m[face.right]);
                let c_max = face.k_geom * b_max;
                max_rate[face.left] += c_max;
                max_rate[face.right] += c_max;
            }
            let mut dt_max = f64::INFINITY;
            for i in 0..self.cell_count {
                if self.active[i] && self.constant_head_m[i].is_none() && max_rate[i] > 0.0 {
                    // Stability condition: dt <= 0.5 * S_y * A / sum(C_ij)
                    let cell_dt = 0.5 * self.specific_yield[i] * self.cell_area_m2 / max_rate[i];
                    if cell_dt < dt_max {
                        dt_max = cell_dt;
                    }
                }
            }
            let n_sub = if dt_max.is_finite() && dt > 0.8 * dt_max {
                (dt / (0.8 * dt_max)).ceil().max(1.0) as usize
            } else {
                1
            };
            let sub_dt = dt / (n_sub as f64);
            let inv_area = 1.0 / self.cell_area_m2;
            let mut delta = vec![0.0; self.cell_count];
            let mut outflow = vec![0.0; self.cell_count];
            let mut face_volume = vec![0.0; self.faces.len()];

            for _ in 0..n_sub {
                delta.fill(0.0);
                outflow.fill(0.0);
                for (face, volume) in self.faces.iter().zip(&mut face_volume) {
                    *volume = 0.0;
                    let l = face.left;
                    let r = face.right;
                    let hl = self.aquifer_bottom_m[l] + storage[l] / self.specific_yield[l];
                    let hr = self.aquifer_bottom_m[r] + storage[r] / self.specific_yield[r];
                    let dh = hl - hr;
                    if dh == 0.0 {
                        continue;
                    }
                    // Upstream-weighted saturated thickness (capped at aquifer thickness).
                    let b_up = if dh > 0.0 {
                        (hl - self.aquifer_bottom_m[l]).clamp(0.0, self.thickness_m[l])
                    } else {
                        (hr - self.aquifer_bottom_m[r]).clamp(0.0, self.thickness_m[r])
                    };
                    if b_up <= 0.0 {
                        continue;
                    }
                    let q_m3_s = face.k_geom * b_up * dh;
                    // Positive volume flows from left -> right.
                    *volume = q_m3_s * sub_dt;
                    outflow[if dh > 0.0 { l } else { r }] += volume.abs();
                }
                // The head drop of a steep aquifer bottom is not part of the stability bound, so
                // a cell can be asked for more water than it holds. Its faces then share what is
                // there. The clamp below would otherwise create the difference.
                for (face, &volume) in self.faces.iter().zip(&face_volume) {
                    let l = face.left;
                    let r = face.right;
                    let source = if volume > 0.0 { l } else { r };
                    let held = storage[source] * self.cell_area_m2;
                    let vol = if self.constant_head_m[source].is_none() && outflow[source] > held {
                        volume * (held / outflow[source])
                    } else {
                        volume
                    };
                    if self.constant_head_m[l].is_none() {
                        delta[l] -= vol * inv_area;
                    } else {
                        boundary_net_volume_m3 += vol;
                    }
                    if self.constant_head_m[r].is_none() {
                        delta[r] += vol * inv_area;
                    } else {
                        boundary_net_volume_m3 -= vol;
                    }
                }
                for i in 0..self.cell_count {
                    if self.active[i] && self.constant_head_m[i].is_none() {
                        storage[i] = (storage[i] + delta[i]).max(0.0);
                    }
                }
            }
        }

        // 2. Head-dependent vertical surface-groundwater exchange (exact analytical decay over dt).
        for i in 0..self.cell_count {
            if !self.active[i] || self.constant_head_m[i].is_some() {
                continue;
            }
            let leak = self.surface_leakance_per_s[i];
            if leak <= 0.0 {
                continue;
            }
            let sy = self.specific_yield[i];
            let h_g = self.aquifer_bottom_m[i] + storage[i] / sy;
            let h_s = surface_depth_m[i].max(0.0);
            let h_surf = self.surface_bed_m[i] + h_s;

            if h_g > h_surf {
                // Exfiltration: water table exceeds both bed elevation and surface stage.
                let dh = h_g - h_surf;
                let factor = 1.0 + 1.0 / sy;
                let dh_eq = dh / factor;
                let frac = (-(-factor * leak * dt).exp_m1()).clamp(0.0, 1.0);
                let transfer = (dh_eq * frac).min(storage[i]);
                if transfer > 0.0 {
                    storage[i] -= transfer;
                    exfil[i] += transfer;
                }
            } else if self.allow_losing_seepage && h_s > 0.0 && h_surf > h_g {
                // Losing reach: connected when H_g > z_s, bounded at riverbed z_s when disconnected.
                let h_eff = h_g.max(self.surface_bed_m[i]);
                let dh = (h_surf - h_eff).max(0.0);
                let factor = if h_g > self.surface_bed_m[i] {
                    1.0 + 1.0 / sy
                } else {
                    1.0
                };
                let dh_eq = dh / factor;
                let frac = (-(-factor * leak * dt).exp_m1()).clamp(0.0, 1.0);
                let transfer = (dh_eq * frac).min(h_s);
                if transfer > 0.0 {
                    storage[i] += transfer;
                    infil_surf[i] = transfer;
                }
            }
        }

        GroundwaterStep {
            next_storage_m: storage,
            next_root_zone_m,
            exfiltrated_m: exfil,
            infiltrated_from_surface_m: infil_surf,
            root_zone_et_volume_m3,
            boundary_net_volume_m3,
        }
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

    fn flat_domain(nx: usize, ny: usize, dx: f64, bed_m: f64) -> TestResult<Domain> {
        let grid = CartesianGrid::new(nx, ny, dx, dx)?;
        let n = nx * ny;
        Ok(Domain::new(
            grid,
            vec![bed_m; n],
            vec![0.04; n],
            vec![true; n],
            SpatialReference::new("projected".into(), "datum".into(), [0.0; 2])?,
        )?)
    }

    #[test]
    fn flat_saturated_aquifer_has_zero_lateral_flow() -> TestResult {
        let domain = flat_domain(5, 5, 100.0, 10.0)?;
        let n = 25;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![0.0; n],
                specific_yield: vec![0.20; n],
                hydraulic_conductivity_m_per_s: vec![1e-3; n],
                surface_leakance_per_s: vec![1e-5; n],
                recharge_fraction: 0.5,
                initial_head_m: Some(vec![8.0; n]), // 2 m below bed
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: None,
                step_interval_s: 0.0,
            },
        )?;
        let step = aq.step(aq.initial_storage_m(), &vec![0.0; n], &vec![0.0; n], 3600.0);
        assert_eq!(step.next_storage_m, aq.initial_storage_m());
        assert!(step.exfiltrated_m.iter().all(|&v| v == 0.0));
        assert_eq!(step.boundary_net_volume_m3, 0.0);
        Ok(())
    }

    #[test]
    fn sloping_aquifer_conserves_lateral_mass() -> TestResult {
        let domain = flat_domain(6, 1, 50.0, 10.0)?;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![0.0; 6],
                specific_yield: vec![0.20; 6],
                hydraulic_conductivity_m_per_s: vec![2e-3; 6],
                surface_leakance_per_s: vec![0.0; 6],
                recharge_fraction: 0.0,
                initial_head_m: Some(vec![7.0, 6.0, 5.0, 4.0, 3.0, 2.0]),
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: None,
                step_interval_s: 0.0,
            },
        )?;
        let init_sum: f64 = aq.initial_storage_m().iter().sum();
        let mut s = aq.initial_storage_m().to_vec();
        for _ in 0..20 {
            let out = aq.step(&s, &[0.0; 6], &[0.0; 6], 1800.0);
            s = out.next_storage_m;
        }
        let end_sum: f64 = s.iter().sum();
        assert!(
            (end_sum - init_sum).abs() < 1e-12,
            "mass drift: init={init_sum}, end={end_sum}"
        );
        let heads = aq.head_field(&s);
        // High end must have dropped and low end must have risen monotonically toward equilibrium.
        assert!(heads[0] < 7.0 && heads[5] > 2.0);
        assert!(heads.windows(2).all(|w| w[0] >= w[1] - 1e-12));
        Ok(())
    }

    #[test]
    fn a_thin_aquifer_on_steep_ground_conserves_water() -> TestResult {
        // 1 m of soil on a 50% slope: each head drop is far larger than the water held.
        let n = 6;
        let bed: Vec<f64> = (0..n).map(|i| 100.0 - 10.0 * i as f64).collect();
        let domain = Domain::new(
            CartesianGrid::new(n, 1, 20.0, 20.0)?,
            bed.clone(),
            vec![0.04; n],
            vec![true; n],
            SpatialReference::new("projected".into(), "datum".into(), [0.0; 2])?,
        )?;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: bed.iter().map(|z| z - 1.0).collect(),
                specific_yield: vec![0.20; n],
                hydraulic_conductivity_m_per_s: vec![2e-3; n],
                surface_leakance_per_s: vec![0.0; n],
                recharge_fraction: 0.0,
                initial_head_m: Some(bed.iter().map(|z| z - 0.5).collect()),
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: None,
                step_interval_s: 0.0,
            },
        )?;
        let init_sum: f64 = aq.initial_storage_m().iter().sum();
        let mut s = aq.initial_storage_m().to_vec();
        for _ in 0..20 {
            s = aq.step(&s, &[0.0; 6], &[0.0; 6], 86_400.0).next_storage_m;
            assert!(s.iter().all(|&v| v >= 0.0));
        }
        let end_sum: f64 = s.iter().sum();
        assert!(
            (end_sum - init_sum).abs() < 1e-12,
            "mass drift: init={init_sum}, end={end_sum}"
        );
        // Everything ends up at the foot of the slope.
        assert!(s[5] > 0.9 * init_sum, "{s:?}");
        Ok(())
    }

    #[test]
    fn constant_head_boundary_matches_analytical_darcy_discharge() -> TestResult {
        // 1D unconfined Dupuit-Forchheimer steady-state benchmark:
        // 10 cells, dx = 10 m, H_0 = 4.0 m, H_9 = 2.0 m, center-to-center L = 90 m, K = 1e-3 m/s.
        // Analytical discharge per unit width: q = K * (H_L^2 - H_R^2) / (2 * L) = 1e-3 * (16 - 4) / 180 = 6.6667e-5 m^2/s.
        // Total Q over width dy = 10 m: Q_exact = 6.6667e-4 m^3/s.
        let n = 10;
        let dx = 10.0;
        let k = 1e-3;
        let domain = flat_domain(n, 1, dx, 10.0)?;
        let mut const_h = vec![None; n];
        const_h[0] = Some(4.0);
        const_h[n - 1] = Some(2.0);
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![0.0; n],
                specific_yield: vec![0.20; n],
                hydraulic_conductivity_m_per_s: vec![k; n],
                surface_leakance_per_s: vec![0.0; n],
                recharge_fraction: 0.0,
                initial_head_m: Some(vec![3.0; n]),
                constant_head_m: Some(const_h),
                allow_losing_seepage: false,
                root_zone: None,
                step_interval_s: 0.0,
            },
        )?;
        let mut s = aq.initial_storage_m().to_vec();
        let dt = 600.0;
        for _ in 0..400 {
            let out = aq.step(&s, &vec![0.0; n], &vec![0.0; n], dt);
            s = out.next_storage_m;
        }
        // Compute steady-state face flux between cells 4 and 5.
        let heads = aq.head_field(&s);
        let q_num = k * heads[4] * (heads[4] - heads[5]) * (dx / dx);
        let q_exact = k * (4.0_f64.powi(2) - 2.0_f64.powi(2)) / (2.0 * 9.0 * dx) * dx;
        let rel_err = (q_num - q_exact).abs() / q_exact;
        assert!(
            rel_err < 0.05,
            "Dupuit-Forchheimer mismatch: q_num={q_num:.6e}, q_exact={q_exact:.6e}, rel_err={rel_err:.3}"
        );
        Ok(())
    }

    #[test]
    fn groundwater_below_surface_produces_zero_exfiltration() -> TestResult {
        let domain = flat_domain(3, 1, 100.0, 5.0)?;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![0.0; 3],
                specific_yield: vec![0.20; 3],
                hydraulic_conductivity_m_per_s: vec![1e-4; 3],
                surface_leakance_per_s: vec![1e-3; 3], // high leakance
                recharge_fraction: 0.0,
                initial_head_m: Some(vec![4.5, 4.0, 3.5]), // strictly below bed = 5.0 m
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: None,
                step_interval_s: 0.0,
            },
        )?;
        let out = aq.step(aq.initial_storage_m(), &[0.0; 3], &[0.0; 3], 3600.0);
        assert!(
            out.exfiltrated_m.iter().all(|&v| v == 0.0),
            "subsurface water below bed must not exfiltrate: {:?}",
            out.exfiltrated_m
        );
        Ok(())
    }

    #[test]
    fn groundwater_above_surface_exfiltrates_to_equilibrium() -> TestResult {
        let domain = flat_domain(1, 1, 100.0, 5.0)?;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![0.0],
                specific_yield: vec![0.25],
                hydraulic_conductivity_m_per_s: vec![0.0],
                surface_leakance_per_s: vec![1e-2],
                recharge_fraction: 0.0,
                initial_head_m: Some(vec![6.0]), // 1.0 m above bed = 5.0 m
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: None,
                step_interval_s: 0.0,
            },
        )?;
        let s0 = aq.initial_storage_m()[0];
        let out = aq.step(&[s0], &[0.0], &[0.0], 10_000.0);
        let h_surf_end = 5.0 + out.exfiltrated_m[0];
        let h_g_end = aq.head_field(&out.next_storage_m)[0];
        assert!(
            (h_g_end - h_surf_end).abs() < 1e-6,
            "must equilibrate: H_g={h_g_end}, H_surf={h_surf_end}"
        );
        assert!(
            ((out.next_storage_m[0] + out.exfiltrated_m[0]) - s0).abs() < 1e-12,
            "vertical exchange must conserve mass"
        );
        Ok(())
    }

    #[test]
    fn rising_and_falling_river_stage_controls_bidirectional_exchange() -> TestResult {
        let domain = flat_domain(1, 1, 100.0, 0.0)?;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![-5.0],
                specific_yield: vec![0.20],
                hydraulic_conductivity_m_per_s: vec![0.0],
                surface_leakance_per_s: vec![1e-4],
                recharge_fraction: 0.0,
                initial_head_m: Some(vec![1.0]), // H_g = 1.0 m above bed = 0.0 m
                constant_head_m: None,
                allow_losing_seepage: true,
                root_zone: None,
                step_interval_s: 0.0,
            },
        )?;
        // 1. Low river stage (0.2 m < H_g = 1.0 m): groundwater discharges into river.
        let low = aq.step(aq.initial_storage_m(), &[0.0], &[0.2], 600.0);
        assert!(low.exfiltrated_m[0] > 0.0);
        assert_eq!(low.infiltrated_from_surface_m[0], 0.0);

        // 2. Rising flood stage (2.0 m > H_g): exfiltration stops and river recharges bank storage.
        let high = aq.step(&low.next_storage_m, &[0.0], &[2.0], 600.0);
        assert_eq!(high.exfiltrated_m[0], 0.0);
        assert!(high.infiltrated_from_surface_m[0] > 0.0);
        assert!(high.next_storage_m[0] > low.next_storage_m[0]);

        // 3. Falling river stage (0.1 m < H_g): stored bank water returns to the river.
        let falling = aq.step(&high.next_storage_m, &[0.0], &[0.1], 600.0);
        assert!(falling.exfiltrated_m[0] > 0.0);
        assert_eq!(falling.infiltrated_from_surface_m[0], 0.0);
        Ok(())
    }

    #[test]
    fn coupled_solver_rainfall_pulse_recharges_and_recedes_conservatively() -> TestResult {
        // 5x1 hillslope draining into valley cell 4: bed = [4, 3, 2, 1, 0] m.
        let grid = CartesianGrid::new(5, 1, 50.0, 50.0)?;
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
                end: 300.0,
                rain: vec![3e-5; 5],
                potential_evaporation: vec![0.0; 5],
                withdrawal: vec![0.0; 5],
                boundaries: Vec::new(),
            },
            ForcingInterval {
                start: 300.0,
                end: 1800.0,
                rain: vec![0.0; 5],
                potential_evaporation: vec![0.0; 5],
                withdrawal: vec![0.0; 5],
                boundaries: Vec::new(),
            },
        ];
        let forcing = ForcingSchedule::new(&domain, &boundaries, intervals)?;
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
        let setup = SolverSetup {
            domain: domain.clone(),
            land: land.clone(),
            boundaries,
            forcing,
            config: SolverConfig {
                max_step: 60.0,
                ..SolverConfig::default()
            },
        };
        let initial = InitialState {
            time: 0.0,
            flow: FlowState::new(&domain, vec![CellState::default(); 5])?,
            soil: SoilState::initialized(&land)?,
        };
        // Water table starts just below bed on hillslope (no exfiltration) and at bed in valley.
        let gw_cfg = GroundwaterConfig {
            aquifer_bottom_m: vec![-2.0, -2.0, -2.0, -2.0, -2.0],
            specific_yield: vec![0.20; 5],
            hydraulic_conductivity_m_per_s: vec![5e-3; 5],
            surface_leakance_per_s: vec![5e-4; 5],
            recharge_fraction: 0.80,
            initial_head_m: Some(vec![3.5, 2.5, 1.5, 0.5, 0.0]),
            constant_head_m: None,
            allow_losing_seepage: false,
            root_zone: None,
            step_interval_s: 0.0,
        };
        let area = domain.grid().cell_area();
        let mut solver = Solver::<CpuRuntime>::new(
            CpuClient::new(CpuDevice::new()),
            setup.clone(),
            initial.clone(),
        )?
        .with_groundwater(gw_cfg.clone())?;
        let init_gw_m3: f64 = solver
            .groundwater_storage()
            .ok_or("groundwater storage present")?
            .iter()
            .sum::<f64>()
            * area;

        solver.advance_to(1800.0, 20_000)?;

        let ledger = solver.ledger();
        let end_gw_m3: f64 = solver
            .groundwater_storage()
            .ok_or("groundwater storage present")?
            .iter()
            .sum::<f64>()
            * area;
        let deep_loss_m3 = 0.20 * ledger.infiltration;
        let total_accounted = ledger.storage + (end_gw_m3 - init_gw_m3) + deep_loss_m3;
        let expected = ledger.rain + ledger.water_adjustment;
        assert!(
            ledger.baseflow_in_m3 > 0.0,
            "valley must receive head-dependent groundwater discharge"
        );
        assert!(
            (total_accounted - expected).abs() < 1e-6 * expected.max(1.0),
            "coupled mass mismatch: accounted={total_accounted}, expected={expected}"
        );
        // Hillslope cells stay below surface -> zero exfiltration on upper hillslopes.
        let step = solver.last_step()?.ok_or("step expected")?;
        assert_eq!(step.sources[0].baseflow_inflow_depth_m, 0.0);
        assert_eq!(step.sources[1].baseflow_inflow_depth_m, 0.0);
        assert!(step.sources[4].baseflow_inflow_depth_m > 0.0);

        // Standalone checkpoint round-trip preserves groundwater storage and ledger.
        let data = solver.snapshot().data()?;
        let mut restored =
            Solver::<CpuRuntime>::new(CpuClient::new(CpuDevice::new()), setup, initial)?;
        restored.restore_data(&data)?;
        let restored = restored.with_groundwater(gw_cfg)?;
        assert_eq!(restored.ledger().baseflow_in_m3, ledger.baseflow_in_m3);
        assert_eq!(restored.groundwater_storage(), solver.groundwater_storage());
        Ok(())
    }

    #[test]
    fn root_zone_dry_period_et_depletes_moisture_and_stops_at_wilting_point() -> TestResult {
        let domain = flat_domain(1, 1, 100.0, 10.0)?;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![0.0],
                specific_yield: vec![0.20],
                hydraulic_conductivity_m_per_s: vec![0.0],
                surface_leakance_per_s: vec![0.0],
                recharge_fraction: 1.0,
                initial_head_m: Some(vec![5.0]),
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: Some(RootZoneConfig {
                    root_depth_m: vec![1.0],
                    porosity: vec![0.45],
                    field_capacity: vec![0.30],
                    wilting_point: vec![0.12],
                    percolation_k_m_per_s: vec![1e-5],
                    percolation_exponent: 2.0,
                    initial_moisture_m: Some(vec![0.30]), // starts at field capacity
                }),
                step_interval_s: 0.0,
            },
        )?;
        let s_gw0 = aq.initial_storage_m().to_vec();
        let mut s_rz = aq.initial_root_zone_m().ok_or("root zone")?.to_vec();
        let mut total_et_m = 0.0;
        // 120 dry days at 5 mm/day PET depletes exponentially toward wilting point 0.12 without crossing it.
        for _ in 0..120 {
            let out = aq.step_coupled(&s_gw0, Some(&s_rz), &[0.0], &[0.005], &[0.0], 86_400.0);
            assert_eq!(
                out.next_storage_m, s_gw0,
                "no percolation below field capacity"
            );
            s_rz = out.next_root_zone_m.ok_or("root zone")?;
            total_et_m += out.root_zone_et_volume_m3 / (100.0 * 100.0);
        }
        assert!(
            s_rz[0] >= 0.12 - 1e-12 && s_rz[0] < 0.13,
            "root zone must deplete toward wilting point 0.12, got {}",
            s_rz[0]
        );
        assert!(
            ((s_rz[0] + total_et_m) - 0.30).abs() < 1e-12,
            "root zone ET mass conservation failed"
        );
        Ok(())
    }

    #[test]
    fn root_zone_buffers_small_rain_and_percolates_above_field_capacity() -> TestResult {
        let domain = flat_domain(1, 1, 100.0, 10.0)?;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![0.0],
                specific_yield: vec![0.20],
                hydraulic_conductivity_m_per_s: vec![0.0],
                surface_leakance_per_s: vec![0.0],
                recharge_fraction: 1.0,
                initial_head_m: Some(vec![5.0]),
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: Some(RootZoneConfig {
                    root_depth_m: vec![1.0],
                    porosity: vec![0.45],
                    field_capacity: vec![0.30],
                    wilting_point: vec![0.12],
                    percolation_k_m_per_s: vec![1e-5],
                    percolation_exponent: 2.0,
                    initial_moisture_m: Some(vec![0.20]), // 100 mm below field capacity
                }),
                step_interval_s: 0.0,
            },
        )?;
        let s_gw0 = aq.initial_storage_m().to_vec();
        let s_rz0 = aq.initial_root_zone_m().ok_or("root zone")?.to_vec();

        // Small storm (40 mm infiltration): absorbed completely by dry root zone, zero recharge!
        let small = aq.step_coupled(&s_gw0, Some(&s_rz0), &[0.04], &[0.0], &[0.0], 3600.0);
        let s_rz1 = small.next_root_zone_m.ok_or("root zone")?;
        assert!((s_rz1[0] - 0.24).abs() < 1e-12);
        assert_eq!(small.next_storage_m[0], s_gw0[0]);

        // Large monsoon storm (120 mm infiltration): pushes moisture to 0.36 > fc=0.30 -> percolates to GW!
        let big = aq.step_coupled(
            &small.next_storage_m,
            Some(&s_rz1),
            &[0.12],
            &[0.0],
            &[0.0],
            3600.0,
        );
        let s_rz2 = big.next_root_zone_m.ok_or("root zone")?;
        let recharged = big.next_storage_m[0] - s_gw0[0];
        assert!(
            recharged > 0.005,
            "excess above field capacity must recharge GW, got {recharged}"
        );
        assert!(
            ((s_rz2[0] + recharged) - 0.36).abs() < 1e-12,
            "root zone + recharge mass conservation failed"
        );
        Ok(())
    }

    #[test]
    fn coupled_surface_root_zone_groundwater_conserves_three_pool_mass() -> TestResult {
        let grid = CartesianGrid::new(5, 1, 50.0, 50.0)?;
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
                end: 300.0,
                rain: vec![4e-5; 5],
                potential_evaporation: vec![5e-8; 5], // ~4.3 mm/day
                withdrawal: vec![0.0; 5],
                boundaries: Vec::new(),
            },
            ForcingInterval {
                start: 300.0,
                end: 1800.0,
                rain: vec![0.0; 5],
                potential_evaporation: vec![5e-8; 5],
                withdrawal: vec![0.0; 5],
                boundaries: Vec::new(),
            },
        ];
        let forcing = ForcingSchedule::new(&domain, &boundaries, intervals)?;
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
        let setup = SolverSetup {
            domain: domain.clone(),
            land: land.clone(),
            boundaries,
            forcing,
            config: SolverConfig {
                max_step: 60.0,
                ..SolverConfig::default()
            },
        };
        let initial = InitialState {
            time: 0.0,
            flow: FlowState::new(&domain, vec![CellState::default(); 5])?,
            soil: SoilState::initialized(&land)?,
        };
        let gw_cfg = GroundwaterConfig {
            aquifer_bottom_m: vec![-2.0; 5],
            specific_yield: vec![0.20; 5],
            hydraulic_conductivity_m_per_s: vec![5e-3; 5],
            surface_leakance_per_s: vec![5e-4; 5],
            recharge_fraction: 1.0,
            initial_head_m: Some(vec![3.5, 2.5, 1.5, 0.5, 0.0]),
            constant_head_m: None,
            allow_losing_seepage: false,
            root_zone: Some(RootZoneConfig {
                root_depth_m: vec![1.0; 5],
                porosity: vec![0.45; 5],
                field_capacity: vec![0.30; 5],
                wilting_point: vec![0.12; 5],
                percolation_k_m_per_s: vec![5e-5; 5],
                percolation_exponent: 2.0,
                initial_moisture_m: Some(vec![0.30; 5]), // starts at field capacity
            }),
            step_interval_s: 0.0,
        };
        let area = domain.grid().cell_area();
        let mut solver = Solver::<CpuRuntime>::new(
            CpuClient::new(CpuDevice::new()),
            setup.clone(),
            initial.clone(),
        )?
        .with_groundwater(gw_cfg.clone())?;
        let init_gw_m3: f64 = solver
            .groundwater_storage()
            .ok_or("gw")?
            .iter()
            .sum::<f64>()
            * area;
        let init_rz_m3: f64 = solver.root_zone_storage().ok_or("rz")?.iter().sum::<f64>() * area;

        solver.advance_to(1800.0, 20_000)?;

        let ledger = solver.ledger();
        let end_gw_m3: f64 = solver
            .groundwater_storage()
            .ok_or("gw")?
            .iter()
            .sum::<f64>()
            * area;
        let end_rz_m3: f64 = solver.root_zone_storage().ok_or("rz")?.iter().sum::<f64>() * area;
        assert!(
            ledger.root_zone_et_m3 > 0.0,
            "root zone ET must deplete soil moisture"
        );
        assert!(
            ledger.baseflow_in_m3 > 0.0,
            "valley must receive groundwater discharge"
        );
        let total_accounted = ledger.storage
            + (end_rz_m3 - init_rz_m3)
            + (end_gw_m3 - init_gw_m3)
            + ledger.root_zone_et_m3;
        let expected = ledger.rain - ledger.evaporation + ledger.water_adjustment;
        assert!(
            (total_accounted - expected).abs() < 1e-6 * expected.max(1.0),
            "3-pool mass conservation failed: accounted={total_accounted}, expected={expected}"
        );

        // Checkpoint round-trip preserves both groundwater and root-zone storage bit-for-bit.
        let data = solver.snapshot().data()?;
        let mut restored =
            Solver::<CpuRuntime>::new(CpuClient::new(CpuDevice::new()), setup, initial)?;
        restored.restore_data(&data)?;
        let restored = restored.with_groundwater(gw_cfg)?;
        assert_eq!(restored.groundwater_storage(), solver.groundwater_storage());
        assert_eq!(restored.root_zone_storage(), solver.root_zone_storage());
        assert_eq!(restored.ledger().root_zone_et_m3, ledger.root_zone_et_m3);
        Ok(())
    }

    #[test]
    fn power_law_percolation_suppresses_partial_saturation_and_respects_lower_capacity()
    -> TestResult {
        let domain = flat_domain(1, 1, 100.0, 10.0)?;
        let make_aq = |exp: f64, init_head: f64| -> TestResult<UnconfinedAquifer> {
            Ok(UnconfinedAquifer::new(
                &domain,
                GroundwaterConfig {
                    aquifer_bottom_m: vec![0.0],
                    specific_yield: vec![0.20],
                    hydraulic_conductivity_m_per_s: vec![0.0],
                    surface_leakance_per_s: vec![0.0],
                    recharge_fraction: 1.0,
                    initial_head_m: Some(vec![init_head]),
                    constant_head_m: None,
                    allow_losing_seepage: false,
                    root_zone: Some(RootZoneConfig {
                        root_depth_m: vec![1.0],
                        porosity: vec![0.50],
                        field_capacity: vec![0.30],
                        wilting_point: vec![0.10],
                        percolation_k_m_per_s: vec![1e-5],
                        percolation_exponent: exp,
                        // 50% effective drainable saturation: 0.30 + 0.5 * (0.50 - 0.30) = 0.40
                        initial_moisture_m: Some(vec![0.40]),
                    }),
                    step_interval_s: 0.0,
                },
            )?)
        };
        let aq1 = make_aq(1.0, 5.0)?;
        let aq2 = make_aq(2.0, 5.0)?;
        let aq3 = make_aq(3.0, 5.0)?;
        let p1 = aq1
            .step_coupled(
                aq1.initial_storage_m(),
                aq1.initial_root_zone_m(),
                &[0.0],
                &[0.0],
                &[0.0],
                100.0,
            )
            .next_storage_m[0]
            - aq1.initial_storage_m()[0];
        let p2 = aq2
            .step_coupled(
                aq2.initial_storage_m(),
                aq2.initial_root_zone_m(),
                &[0.0],
                &[0.0],
                &[0.0],
                100.0,
            )
            .next_storage_m[0]
            - aq2.initial_storage_m()[0];
        let p3 = aq3
            .step_coupled(
                aq3.initial_storage_m(),
                aq3.initial_root_zone_m(),
                &[0.0],
                &[0.0],
                &[0.0],
                100.0,
            )
            .next_storage_m[0]
            - aq3.initial_storage_m()[0];
        // At S_e = 0.5: n=2 is 0.5x of n=1 (25% of K_v), n=3 is 0.25x of n=1 (12.5% of K_v).
        assert!(((p2 / p1) - 0.5).abs() < 1e-12, "ratio p2/p1={}", p2 / p1);
        assert!(((p3 / p1) - 0.25).abs() < 1e-12, "ratio p3/p1={}", p3 / p1);

        // Full lower aquifer (H_g == z_s = 10.0 m): downward percolation capped to 0.0,
        // and saturation excess above porosity returns cleanly to surface!
        let aq_full = make_aq(2.0, 10.0)?;
        let out_full = aq_full.step_coupled(
            aq_full.initial_storage_m(),
            aq_full.initial_root_zone_m(),
            &[0.15], // 0.40 + 0.15 = 0.55 > max 0.50 -> 0.05 m excess
            &[0.0],
            &[0.0],
            100.0,
        );
        assert_eq!(out_full.next_storage_m[0], aq_full.initial_storage_m()[0]);
        assert!((out_full.exfiltrated_m[0] - 0.05).abs() < 1e-12);
        assert!((out_full.next_root_zone_m.ok_or("rz")?[0] - 0.50).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn disconnected_losing_river_bounds_leakage_at_riverbed() -> TestResult {
        let domain = flat_domain(1, 1, 100.0, 0.0)?;
        let make_aq = |head: f64| -> TestResult<UnconfinedAquifer> {
            Ok(UnconfinedAquifer::new(
                &domain,
                GroundwaterConfig {
                    aquifer_bottom_m: vec![-100.0],
                    specific_yield: vec![0.20],
                    hydraulic_conductivity_m_per_s: vec![0.0],
                    surface_leakance_per_s: vec![1e-4],
                    recharge_fraction: 0.0,
                    initial_head_m: Some(vec![head]),
                    constant_head_m: None,
                    allow_losing_seepage: true,
                    root_zone: None,
                    step_interval_s: 0.0,
                },
            )?)
        };
        // Water table 5 m vs 50 m below riverbed z_s = 0.0 m: disconnected leakage must be identical!
        let shallow_disc = make_aq(-5.0)?;
        let deep_disc = make_aq(-50.0)?;
        let l1 = shallow_disc
            .step(shallow_disc.initial_storage_m(), &[0.0], &[1.0], 600.0)
            .infiltrated_from_surface_m[0];
        let l2 = deep_disc
            .step(deep_disc.initial_storage_m(), &[0.0], &[1.0], 600.0)
            .infiltrated_from_surface_m[0];
        assert!(l1 > 0.0, "disconnected losing river must still seep");
        assert!(
            (l1 - l2).abs() < 1e-12,
            "disconnected leakage must not grow with depth: l1={l1}, l2={l2}"
        );
        Ok(())
    }

    #[test]
    fn multirate_groundwater_converges_to_tightly_coupled_reference() -> TestResult {
        let run = |interval_s: f64| -> TestResult<(Vec<f64>, Vec<f64>, f64)> {
            let grid = CartesianGrid::new(5, 1, 50.0, 50.0)?;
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
                    end: 300.0,
                    rain: vec![4e-5; 5],
                    potential_evaporation: vec![5e-8; 5],
                    withdrawal: vec![0.0; 5],
                    boundaries: Vec::new(),
                },
                ForcingInterval {
                    start: 300.0,
                    end: 1800.0,
                    rain: vec![0.0; 5],
                    potential_evaporation: vec![5e-8; 5],
                    withdrawal: vec![0.0; 5],
                    boundaries: Vec::new(),
                },
            ];
            let forcing = ForcingSchedule::new(&domain, &boundaries, intervals)?;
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
            let setup = SolverSetup {
                domain: domain.clone(),
                land: land.clone(),
                boundaries,
                forcing,
                config: SolverConfig {
                    max_step: 60.0,
                    ..SolverConfig::default()
                },
            };
            let initial = InitialState {
                time: 0.0,
                flow: FlowState::new(&domain, vec![CellState::default(); 5])?,
                soil: SoilState::initialized(&land)?,
            };
            let gw_cfg = GroundwaterConfig {
                aquifer_bottom_m: vec![-2.0; 5],
                specific_yield: vec![0.20; 5],
                hydraulic_conductivity_m_per_s: vec![5e-3; 5],
                surface_leakance_per_s: vec![5e-4; 5],
                recharge_fraction: 1.0,
                initial_head_m: Some(vec![3.5, 2.5, 1.5, 0.5, 0.0]),
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: Some(RootZoneConfig {
                    root_depth_m: vec![1.0; 5],
                    porosity: vec![0.45; 5],
                    field_capacity: vec![0.30; 5],
                    wilting_point: vec![0.12; 5],
                    percolation_k_m_per_s: vec![5e-5; 5],
                    percolation_exponent: 2.0,
                    initial_moisture_m: Some(vec![0.30; 5]),
                }),
                step_interval_s: interval_s,
            };
            let area = domain.grid().cell_area();
            let mut solver =
                Solver::<CpuRuntime>::new(CpuClient::new(CpuDevice::new()), setup, initial)?
                    .with_groundwater(gw_cfg)?;
            let init_gw: f64 = solver
                .groundwater_storage()
                .ok_or("gw")?
                .iter()
                .sum::<f64>()
                * area;
            let init_rz: f64 = solver.root_zone_storage().ok_or("rz")?.iter().sum::<f64>() * area;
            solver.advance_to(1800.0, 20_000)?;
            let ledger = solver.ledger();
            let end_gw: f64 = solver
                .groundwater_storage()
                .ok_or("gw")?
                .iter()
                .sum::<f64>()
                * area;
            let end_rz: f64 = solver.root_zone_storage().ok_or("rz")?.iter().sum::<f64>() * area;
            let pending_infil: f64 = solver
                .pending_groundwater_infiltration()
                .map(|v| v.iter().sum::<f64>() * area)
                .unwrap_or(0.0);
            let total_accounted = ledger.storage
                + (end_rz - init_rz)
                + (end_gw - init_gw)
                + ledger.root_zone_et_m3
                + pending_infil;
            let expected = ledger.rain - ledger.evaporation + ledger.water_adjustment;
            let mass_err = (total_accounted - expected).abs();
            let heads = solver.groundwater_head().ok_or("head")?;
            let depths: Vec<f64> = solver.state()?.cells().iter().map(|c| c.h).collect();
            Ok((heads, depths, mass_err))
        };
        let (h_ref, d_ref, err_ref) = run(0.0)?;
        let (h_60, d_60, err_60) = run(60.0)?;
        let (h_300, d_300, err_300) = run(300.0)?;
        assert!(err_ref < 1e-6 && err_60 < 1e-6 && err_300 < 1e-6);
        let head_err_60 = h_ref
            .iter()
            .zip(&h_60)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let head_err_300 = h_ref
            .iter()
            .zip(&h_300)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let depth_err_60 = d_ref
            .iter()
            .zip(&d_60)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let depth_err_300 = d_ref
            .iter()
            .zip(&d_300)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(head_err_60 < 5e-3, "60s head err too large: {head_err_60}");
        assert!(
            head_err_300 < 2e-2,
            "300s head err too large: {head_err_300}"
        );
        assert!(
            depth_err_60 < 5e-3,
            "60s depth err too large: {depth_err_60}"
        );
        assert!(
            depth_err_300 < 2e-2,
            "300s depth err too large: {depth_err_300}"
        );
        assert!(
            head_err_60 <= head_err_300 + 1e-6,
            "finer multirate interval must not worsen head error"
        );
        Ok(())
    }

    #[test]
    fn spin_up_builds_realistic_hillslope_to_valley_water_table() -> TestResult {
        // 5x1 hillslope draining into valley cell 4 over 60 days of tropical rainfall (10 mm/day) and ET (4 mm/day).
        let grid = CartesianGrid::new(5, 1, 100.0, 100.0)?;
        let domain = Domain::new(
            grid,
            vec![20.0, 15.0, 10.0, 5.0, 2.0],
            vec![0.04; 5],
            vec![true; 5],
            SpatialReference::new("projected".into(), "datum".into(), [0.0; 2])?,
        )?;
        let aq = UnconfinedAquifer::new(
            &domain,
            GroundwaterConfig {
                aquifer_bottom_m: vec![10.0, 5.0, 0.0, -5.0, -8.0],
                specific_yield: vec![0.15; 5],
                hydraulic_conductivity_m_per_s: vec![5e-4; 5],
                surface_leakance_per_s: vec![1e-6, 1e-6, 1e-6, 1e-6, 1e-5],
                recharge_fraction: 1.0,
                initial_head_m: Some(vec![16.0, 11.0, 6.0, 1.0, 0.0]),
                constant_head_m: None,
                allow_losing_seepage: false,
                root_zone: Some(RootZoneConfig {
                    root_depth_m: vec![1.0; 5],
                    porosity: vec![0.45; 5],
                    field_capacity: vec![0.30; 5],
                    wilting_point: vec![0.12; 5],
                    percolation_k_m_per_s: vec![1e-5; 5],
                    percolation_exponent: 2.0,
                    initial_moisture_m: Some(vec![0.25; 5]),
                }),
                step_interval_s: 0.0,
            },
        )?;
        let infil = vec![vec![0.010; 5]; 60];
        let pet = vec![vec![0.004; 5]; 60];
        let (heads, rz) = aq.spin_up(&infil, &pet, 86_400.0)?;
        let rz = rz.ok_or("root zone expected")?;
        // Valley head must rise closer to the surface than initial 0.0 m without exceeding bed + small seepage head.
        assert!(
            heads[4] > 0.5 && heads[4] <= 2.1,
            "valley head={}",
            heads[4]
        );
        // Hillslope water table must stay monotonically above valley and below ground surface.
        assert!(heads.windows(2).all(|w| w[0] > w[1]));
        assert!(rz.iter().all(|&m| (0.12..=0.45).contains(&m)));
        Ok(())
    }
}
