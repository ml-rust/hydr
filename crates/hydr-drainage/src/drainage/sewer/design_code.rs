//! Sanitary flow generation, pipe materials, and parameterized sewer design codes.

use super::error::SewerError;

const SECONDS_PER_DAY: f64 = 86_400.0;

/// Sanitary wastewater peak flow factor formula.
///
/// `P_thousands` is the cumulative upstream population equivalent divided by `1000`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "formula", rename_all = "snake_case"))]
pub enum PeakFlowFormula {
    /// Harmon formula `PFF = 1 + 14 / (4 + sqrt(P_thousands))`, clamped to `[min_pff, max_pff]`.
    Harmon {
        /// Lower clamp on the peak flow factor (dimensionless, `> 0`).
        min_pff: f64,
        /// Upper clamp on the peak flow factor (dimensionless, `>= min_pff`).
        max_pff: f64,
    },
    /// Babbitt formula `PFF = 5 / P_thousands^0.2`, clamped to `[min_pff, max_pff]`.
    ///
    /// Zero population returns `max_pff`.
    Babbitt {
        /// Lower clamp on the peak flow factor (dimensionless, `> 0`).
        min_pff: f64,
        /// Upper clamp on the peak flow factor (dimensionless, `>= min_pff`).
        max_pff: f64,
    },
    /// Power law `PFF = coeff * P_thousands^exponent`, clamped to `[min_pff, max_pff]`.
    ///
    /// Zero population returns `max_pff` for a negative exponent, `min_pff` for a positive
    /// exponent, and the clamped `coeff` for a zero exponent.
    PowerLaw {
        /// Leading multiplier (dimensionless, `> 0`, e.g. `4.7`).
        coeff: f64,
        /// Exponent applied to `P_thousands` (dimensionless, e.g. `-0.11`).
        exponent: f64,
        /// Lower clamp on the peak flow factor (dimensionless, `> 0`).
        min_pff: f64,
        /// Upper clamp on the peak flow factor (dimensionless, `>= min_pff`).
        max_pff: f64,
    },
    /// Constant peak flow multiplier (dimensionless, `> 0`, e.g. `6.0` for `6 × DWF`).
    FixedFactor(f64),
}

impl PeakFlowFormula {
    /// Validates that all parameters are finite and within bounds.
    pub fn validate(&self) -> Result<(), SewerError> {
        let clamp_ok =
            |min: f64, max: f64| min.is_finite() && max.is_finite() && min > 0.0 && max >= min;
        let valid = match *self {
            Self::Harmon { min_pff, max_pff } | Self::Babbitt { min_pff, max_pff } => {
                clamp_ok(min_pff, max_pff)
            }
            Self::PowerLaw {
                coeff,
                exponent,
                min_pff,
                max_pff,
            } => {
                coeff.is_finite()
                    && coeff > 0.0
                    && exponent.is_finite()
                    && clamp_ok(min_pff, max_pff)
            }
            Self::FixedFactor(factor) => factor.is_finite() && factor > 0.0,
        };
        if valid {
            Ok(())
        } else {
            Err(SewerError::InvalidRules(format!(
                "peak flow formula needs finite parameters, a positive coefficient, and 0 < min_pff <= max_pff, got {self:?}"
            )))
        }
    }

    /// Returns the peak flow factor (dimensionless) for cumulative `population_equivalent` (`PE`).
    #[must_use]
    pub fn peak_factor(&self, population_equivalent: f64) -> f64 {
        let p_thousands = population_equivalent.max(0.0) / 1000.0;
        match *self {
            Self::Harmon { min_pff, max_pff } => {
                (1.0 + 14.0 / (4.0 + p_thousands.sqrt())).clamp(min_pff, max_pff)
            }
            Self::Babbitt { min_pff, max_pff } => {
                if p_thousands <= 0.0 {
                    max_pff
                } else {
                    (5.0 / p_thousands.powf(0.2)).clamp(min_pff, max_pff)
                }
            }
            Self::PowerLaw {
                coeff,
                exponent,
                min_pff,
                max_pff,
            } => {
                if p_thousands > 0.0 {
                    (coeff * p_thousands.powf(exponent)).clamp(min_pff, max_pff)
                } else if exponent < 0.0 {
                    max_pff
                } else if exponent > 0.0 {
                    min_pff
                } else {
                    coeff.clamp(min_pff, max_pff)
                }
            }
            Self::FixedFactor(factor) => factor,
        }
    }
}

/// Sanitary wastewater flow generation for a [`SewerDesignCode`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SewerFlowConfig {
    /// Average dry weather contribution per population equivalent (`L/(PE·day)`, `> 0`).
    pub per_capita_l_per_day: f64,
    /// Peak flow factor formula applied to cumulative upstream population equivalent.
    pub peak_formula: PeakFlowFormula,
    /// Groundwater infiltration per kilometre of upstream sewer (`L/(s·km)`, `>= 0`).
    pub infiltration_l_per_s_per_km: f64,
}

impl SewerFlowConfig {
    /// Validates flow generation parameters.
    pub fn validate(&self) -> Result<(), SewerError> {
        if !self.per_capita_l_per_day.is_finite() || self.per_capita_l_per_day <= 0.0 {
            return Err(SewerError::InvalidRules(format!(
                "per_capita_l_per_day must be finite and > 0, got {}",
                self.per_capita_l_per_day
            )));
        }
        self.peak_formula.validate()?;
        if !self.infiltration_l_per_s_per_km.is_finite() || self.infiltration_l_per_s_per_km < 0.0 {
            return Err(SewerError::InvalidRules(format!(
                "infiltration_l_per_s_per_km must be finite and >= 0, got {}",
                self.infiltration_l_per_s_per_km
            )));
        }
        Ok(())
    }

    /// Average dry weather flow for `cumulative_pe` population equivalent (`m³/s`).
    #[must_use]
    pub fn adwf_m3s(&self, cumulative_pe: f64) -> f64 {
        cumulative_pe.max(0.0) * self.per_capita_l_per_day / (1000.0 * SECONDS_PER_DAY)
    }

    /// Groundwater infiltration for `cumulative_length_m` of upstream sewer (`m³/s`).
    #[must_use]
    pub fn infiltration_m3s(&self, cumulative_length_m: f64) -> f64 {
        (cumulative_length_m.max(0.0) / 1000.0) * self.infiltration_l_per_s_per_km / 1000.0
    }
}

/// Sewer pipe material supplying Manning `n` for gravity flow and Hazen-Williams `C` for
/// pressure rising mains.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "material", rename_all = "snake_case"))]
pub enum SewerPipeMaterial {
    /// Vitrified clay pipe (`n = 0.013`, `C = 110`).
    Vcp,
    /// High-density polyethylene (`n = 0.011`, `C = 150`).
    Hdpe,
    /// Unplasticized polyvinyl chloride (`n = 0.011`, `C = 140`).
    Upvc,
    /// Cement-mortar lined ductile iron (`n = 0.013`, `C = 130`).
    DuctileIron,
    /// Reinforced concrete pipe (`n = 0.013`, `C = 120`).
    ReinforcedConcrete,
    /// User-defined material with explicit roughness coefficients.
    Custom {
        /// Non-empty display label.
        label: String,
        /// Manning roughness coefficient `n` (`s/m^(1/3)`, `> 0`).
        manning_n: f64,
        /// Hazen-Williams roughness coefficient `C` (dimensionless, `> 0`).
        hazen_williams_c: f64,
    },
}

impl SewerPipeMaterial {
    /// Manning roughness coefficient `n` for gravity flow (`s/m^(1/3)`).
    #[must_use]
    pub fn manning_n(&self) -> f64 {
        match self {
            Self::Vcp | Self::DuctileIron | Self::ReinforcedConcrete => 0.013,
            Self::Hdpe | Self::Upvc => 0.011,
            Self::Custom { manning_n, .. } => *manning_n,
        }
    }

    /// Hazen-Williams roughness coefficient `C` for pressure rising mains (dimensionless).
    #[must_use]
    pub fn hazen_williams_c(&self) -> f64 {
        match self {
            Self::Vcp => 110.0,
            Self::Hdpe => 150.0,
            Self::Upvc => 140.0,
            Self::DuctileIron => 130.0,
            Self::ReinforcedConcrete => 120.0,
            Self::Custom {
                hazen_williams_c, ..
            } => *hazen_williams_c,
        }
    }

    /// Short display label for schedules.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::Vcp => "VCP",
            Self::Hdpe => "HDPE",
            Self::Upvc => "uPVC",
            Self::DuctileIron => "DI",
            Self::ReinforcedConcrete => "RCP",
            Self::Custom { label, .. } => label.as_str(),
        }
    }

    /// Validates that a custom material has a label and finite positive coefficients.
    pub fn validate(&self) -> Result<(), SewerError> {
        let Self::Custom {
            label,
            manning_n,
            hazen_williams_c,
        } = self
        else {
            return Ok(());
        };
        if label.trim().is_empty() {
            return Err(SewerError::InvalidMaterial(
                "custom sewer pipe material label must not be empty".to_owned(),
            ));
        }
        if !manning_n.is_finite() || *manning_n <= 0.0 {
            return Err(SewerError::InvalidMaterial(format!(
                "custom material `{label}` manning_n must be finite and > 0, got {manning_n}"
            )));
        }
        if !hazen_williams_c.is_finite() || *hazen_williams_c <= 0.0 {
            return Err(SewerError::InvalidMaterial(format!(
                "custom material `{label}` hazen_williams_c must be finite and > 0, got {hazen_williams_c}"
            )));
        }
        Ok(())
    }
}

/// Parameterized sanitary sewer design code for flow estimation, hydraulics, cover, manhole
/// spacing, and backdrop thresholds.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SewerDesignCode {
    /// Non-empty standard name (e.g. `"EN 752 / Sewers for Adoption"`).
    pub name: String,
    /// Wastewater flow generation and peak factor rules.
    pub flow_config: SewerFlowConfig,
    /// Maximum normal depth ratio `d/D` (dimensionless, `(0, 1]`).
    pub max_depth_ratio_d_over_d: f64,
    /// Minimum self-cleansing velocity (`m/s`).
    pub min_velocity_ms: f64,
    /// Maximum non-scouring velocity (`m/s`).
    pub max_velocity_ms: f64,
    /// Minimum boundary tractive shear stress `τ = ρ g R S` (`Pa`).
    pub min_tractive_shear_pa: f64,
    /// Minimum internal diameter for public gravity sewers (`m`).
    pub min_public_diameter_m: f64,
    /// Minimum soil cover above the pipe crown (`m`).
    pub min_cover_m: f64,
    /// Maximum soil cover above the pipe crown (`m`).
    pub max_cover_m: f64,
    /// Maximum centre-to-centre manhole spacing (`m`).
    pub max_manhole_spacing_m: f64,
    /// Incoming-to-outlet invert drop that requires a backdrop manhole (`m`).
    pub backdrop_drop_threshold_m: f64,
}

impl SewerDesignCode {
    /// BS EN 752 and Sewers for Adoption preset: `180 L/PE/d`, `6 × DWF`, `0.15 L/s/km`
    /// infiltration, `d/D <= 0.75`, `0.75–3.0 m/s`, `2.0 Pa`, `150 mm` minimum diameter,
    /// `1.2–6.0 m` cover, `90 m` spacing, `0.60 m` backdrop drop.
    #[must_use]
    pub fn en_752() -> Self {
        Self {
            name: "EN 752 / Sewers for Adoption".to_owned(),
            flow_config: SewerFlowConfig {
                per_capita_l_per_day: 180.0,
                peak_formula: PeakFlowFormula::FixedFactor(6.0),
                infiltration_l_per_s_per_km: 0.15,
            },
            max_depth_ratio_d_over_d: 0.75,
            min_velocity_ms: 0.75,
            max_velocity_ms: 3.0,
            min_tractive_shear_pa: 2.0,
            min_public_diameter_m: 0.150,
            min_cover_m: 1.20,
            max_cover_m: 6.0,
            max_manhole_spacing_m: 90.0,
            backdrop_drop_threshold_m: 0.60,
        }
    }

    /// Ten States Standards (GLUMRB) preset: `100 gpcd = 378.54 L/PE/d`, Harmon peak factor
    /// clamped to `[1.5, 4.0]`, `0.20 L/s/km` infiltration, `d/D <= 0.75`, `0.60–4.50 m/s`,
    /// `1.0 Pa`, `200 mm` minimum diameter, `0.9–7.5 m` cover, `120 m` spacing, `0.61 m`
    /// backdrop drop.
    ///
    /// The `100 gpcd` allowance already includes normal infiltration. The `0.20 L/s/km` term is a
    /// conservative extra inflow and infiltration allowance; set it to zero through
    /// [`Self::custom`] or the `flow_config` field to use the baseline allowance alone.
    #[must_use]
    pub fn ten_states_us() -> Self {
        Self {
            name: "Ten States Standards (GLUMRB)".to_owned(),
            flow_config: SewerFlowConfig {
                per_capita_l_per_day: 378.54,
                peak_formula: PeakFlowFormula::Harmon {
                    min_pff: 1.5,
                    max_pff: 4.0,
                },
                infiltration_l_per_s_per_km: 0.20,
            },
            max_depth_ratio_d_over_d: 0.75,
            min_velocity_ms: 0.60,
            max_velocity_ms: 4.50,
            min_tractive_shear_pa: 1.0,
            min_public_diameter_m: 0.200,
            min_cover_m: 0.90,
            max_cover_m: 7.50,
            max_manhole_spacing_m: 120.0,
            backdrop_drop_threshold_m: 0.61,
        }
    }

    /// Malaysian Sewerage Industry Guidelines Volume 3 preset: `225 L/PE/d`,
    /// `4.7 × (PE/1000)^-0.11` clamped to `[1.0, 4.7]`, no infiltration term, `d/D <= 0.75`,
    /// `0.80–4.00 m/s`, `2.0 Pa`, `225 mm` minimum diameter, `1.2–6.0 m` cover, `100 m` spacing,
    /// `0.60 m` backdrop drop.
    #[must_use]
    pub fn msig_vol3() -> Self {
        Self {
            name: "MSIG Vol. 3 (Sewerage)".to_owned(),
            flow_config: SewerFlowConfig {
                per_capita_l_per_day: 225.0,
                peak_formula: PeakFlowFormula::PowerLaw {
                    coeff: 4.7,
                    exponent: -0.11,
                    min_pff: 1.0,
                    max_pff: 4.7,
                },
                infiltration_l_per_s_per_km: 0.0,
            },
            max_depth_ratio_d_over_d: 0.75,
            min_velocity_ms: 0.80,
            max_velocity_ms: 4.00,
            min_tractive_shear_pa: 2.0,
            min_public_diameter_m: 0.225,
            min_cover_m: 1.20,
            max_cover_m: 6.00,
            max_manhole_spacing_m: 100.0,
            backdrop_drop_threshold_m: 0.60,
        }
    }

    /// Custom design code with `flow_config` and the [`Self::en_752`] hydraulic limits.
    ///
    /// Adjust limits through the fields or the `with_*` builders. [`SewerNetwork::analyze`]
    /// validates the code before use.
    ///
    /// [`SewerNetwork::analyze`]: super::SewerNetwork::analyze
    #[must_use]
    pub fn custom(name: impl Into<String>, flow_config: SewerFlowConfig) -> Self {
        Self {
            name: name.into(),
            flow_config,
            ..Self::en_752()
        }
    }

    /// Sets the maximum normal depth ratio `d/D` (dimensionless).
    #[must_use]
    pub fn with_max_depth_ratio(mut self, max_depth_ratio_d_over_d: f64) -> Self {
        self.max_depth_ratio_d_over_d = max_depth_ratio_d_over_d;
        self
    }

    /// Sets the minimum and maximum velocities (`m/s`).
    #[must_use]
    pub fn with_velocity_bounds(mut self, min_velocity_ms: f64, max_velocity_ms: f64) -> Self {
        self.min_velocity_ms = min_velocity_ms;
        self.max_velocity_ms = max_velocity_ms;
        self
    }

    /// Sets the minimum tractive shear stress (`Pa`).
    #[must_use]
    pub fn with_min_tractive_shear(mut self, min_tractive_shear_pa: f64) -> Self {
        self.min_tractive_shear_pa = min_tractive_shear_pa;
        self
    }

    /// Sets the minimum public sewer diameter (`m`).
    #[must_use]
    pub fn with_min_public_diameter(mut self, min_public_diameter_m: f64) -> Self {
        self.min_public_diameter_m = min_public_diameter_m;
        self
    }

    /// Sets the minimum and maximum crown cover (`m`).
    #[must_use]
    pub fn with_cover_bounds(mut self, min_cover_m: f64, max_cover_m: f64) -> Self {
        self.min_cover_m = min_cover_m;
        self.max_cover_m = max_cover_m;
        self
    }

    /// Sets the maximum manhole spacing (`m`).
    #[must_use]
    pub fn with_max_manhole_spacing(mut self, max_manhole_spacing_m: f64) -> Self {
        self.max_manhole_spacing_m = max_manhole_spacing_m;
        self
    }

    /// Sets the invert drop that requires a backdrop manhole (`m`).
    #[must_use]
    pub fn with_backdrop_drop_threshold(mut self, backdrop_drop_threshold_m: f64) -> Self {
        self.backdrop_drop_threshold_m = backdrop_drop_threshold_m;
        self
    }

    /// Validates every parameter of this design code.
    pub fn validate(&self) -> Result<(), SewerError> {
        if self.name.trim().is_empty() {
            return Err(SewerError::InvalidRules(
                "design code name must not be empty".to_owned(),
            ));
        }
        self.flow_config.validate()?;
        let ordered =
            |min: f64, max: f64| min.is_finite() && max.is_finite() && min >= 0.0 && max >= min;
        let positive = |value: f64| value.is_finite() && value > 0.0;
        let checks = [
            (
                positive(self.max_depth_ratio_d_over_d) && self.max_depth_ratio_d_over_d <= 1.0,
                "max_depth_ratio_d_over_d must be in (0, 1]",
            ),
            (
                ordered(self.min_velocity_ms, self.max_velocity_ms),
                "velocity bounds must be finite with 0 <= min_velocity_ms <= max_velocity_ms",
            ),
            (
                self.min_tractive_shear_pa.is_finite() && self.min_tractive_shear_pa >= 0.0,
                "min_tractive_shear_pa must be finite and >= 0",
            ),
            (
                positive(self.min_public_diameter_m),
                "min_public_diameter_m must be finite and > 0",
            ),
            (
                ordered(self.min_cover_m, self.max_cover_m),
                "cover bounds must be finite with 0 <= min_cover_m <= max_cover_m",
            ),
            (
                positive(self.max_manhole_spacing_m),
                "max_manhole_spacing_m must be finite and > 0",
            ),
            (
                positive(self.backdrop_drop_threshold_m),
                "backdrop_drop_threshold_m must be finite and > 0",
            ),
        ];
        match checks.iter().find(|(ok, _)| !ok) {
            Some((_, message)) => Err(SewerError::InvalidRules(format!(
                "design code `{}`: {message}",
                self.name
            ))),
            None => Ok(()),
        }
    }
}
