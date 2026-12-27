//! Hydraulic control structures (weirs, orifices) and time-varying lateral inflow hydrographs.

use super::super::DrainageError;
use std::f64::consts::PI;

/// Transverse or broad-crested rectangular weir geometry classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeirKind {
    /// Transverse / broad-crested rectangular weir (`Q = C_d * L * H^(3/2)`).
    Transverse,
}

/// Static specification of a weir link connecting two nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct WeirSpec {
    /// Unique link identifier.
    pub id: String,
    /// Upstream node identifier.
    pub from_node: String,
    /// Downstream node identifier.
    pub to_node: String,
    /// Weir geometry kind.
    pub kind: WeirKind,
    /// Weir crest height above `from_node` invert (`m`, `>= 0`).
    pub crest_height_m: f64,
    /// Weir crest length `L` (`m`, `> 0`).
    pub crest_length_m: f64,
    /// Nominal opening height above crest (`m`, `> 0`).
    pub opening_height_m: f64,
    /// Weir discharge coefficient `C_d` in SI units (`m^(1/2)/s`, `> 0`).
    pub discharge_coeff: f64,
    /// Number of end contractions (`0`, `1`, or `2`).
    pub end_contractions: u32,
    /// When `true`, prevents reverse flow from `to_node` to `from_node`.
    pub flap_gate: bool,
}

impl WeirSpec {
    /// Validates weir geometry and discharge parameters.
    pub fn validate(&self) -> Result<(), DrainageError> {
        if self.id.trim().is_empty() {
            return Err(DrainageError::input("weir id must not be empty"));
        }
        if !self.crest_height_m.is_finite()
            || self.crest_height_m < 0.0
            || !self.crest_length_m.is_finite()
            || self.crest_length_m <= 0.0
            || !self.opening_height_m.is_finite()
            || self.opening_height_m <= 0.0
            || !self.discharge_coeff.is_finite()
            || self.discharge_coeff <= 0.0
        {
            return Err(DrainageError::input(format!(
                "weir `{}` has invalid crest_height_m, crest_length_m, opening_height_m, or discharge_coeff",
                self.id
            )));
        }
        Ok(())
    }
}

/// Instantaneous hydraulic evaluation of a weir link.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeirHydraulics {
    /// Signed discharge (`m³/s`, positive `from_node -> to_node`).
    pub flow_m3_per_s: f64,
    /// Effective head above crest on the upstream side (`m`).
    pub head_over_crest_m: f64,
    /// Villemonte submergence reduction factor in `[0.0, 1.0]`.
    pub submergence_factor: f64,
    /// True when downstream head exceeds the weir crest.
    pub submerged: bool,
}

/// Evaluates rectangular transverse / broad-crested weir discharge with Villemonte submergence.
///
/// Free-flow discharge uses `Q = C_d * L_eff * H_1^(3/2)` where `L_eff = max(L - 0.1 * N_c * H_1, 0)`.
/// When downstream head exceeds crest (`H_2 > 0`), applies the Villemonte (1947) factor
/// `[1 - (H_2 / H_1)^(3/2)]^0.385`.
pub fn evaluate_weir_flow(
    spec: &WeirSpec,
    from_invert_m: f64,
    h_from: f64,
    h_to: f64,
    setting: f64,
) -> WeirHydraulics {
    let setting = setting.clamp(0.0, 1.0);
    if setting <= 0.0 {
        return WeirHydraulics {
            flow_m3_per_s: 0.0,
            head_over_crest_m: 0.0,
            submergence_factor: 1.0,
            submerged: false,
        };
    }

    let z_crest = from_invert_m + spec.crest_height_m;
    let (sign, h_up, h_down) = if h_from >= h_to {
        (1.0, h_from, h_to)
    } else if spec.flap_gate {
        return WeirHydraulics {
            flow_m3_per_s: 0.0,
            head_over_crest_m: 0.0,
            submergence_factor: 1.0,
            submerged: false,
        };
    } else {
        (-1.0, h_to, h_from)
    };

    let h1 = (h_up - z_crest).max(0.0);
    let h2 = (h_down - z_crest).max(0.0);
    if h1 <= 1e-9 {
        return WeirHydraulics {
            flow_m3_per_s: 0.0,
            head_over_crest_m: 0.0,
            submergence_factor: 1.0,
            submerged: false,
        };
    }

    let l_eff = (spec.crest_length_m - 0.1 * f64::from(spec.end_contractions) * h1).max(0.0);
    let q_free = match spec.kind {
        WeirKind::Transverse => spec.discharge_coeff * l_eff * h1.powf(1.5),
    };

    let (submerged, submergence_factor) = if h2 > 1e-9 {
        let ratio = (h2 / h1).clamp(0.0, 1.0);
        let factor = (1.0 - ratio.powf(1.5)).max(0.0).powf(0.385);
        (true, factor)
    } else {
        (false, 1.0)
    };

    WeirHydraulics {
        flow_m3_per_s: sign * setting * q_free * submergence_factor,
        head_over_crest_m: h1,
        submergence_factor,
        submerged,
    }
}

/// Orientation of an orifice opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrificeKind {
    /// Vertical side-wall orifice.
    Side,
    /// Horizontal bottom orifice.
    Bottom,
}

/// Cross-section shape of an orifice opening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OrificeShape {
    /// Circular orifice of diameter `diameter_m` (`m`, `> 0`).
    Circular {
        /// Orifice diameter in meters.
        diameter_m: f64,
    },
    /// Rectangular orifice of `width_m` by `height_m` (`m`, `> 0`).
    Rectangular {
        /// Orifice width in meters.
        width_m: f64,
        /// Orifice height in meters.
        height_m: f64,
    },
}

impl OrificeShape {
    /// Validates orifice opening dimensions.
    pub fn validate(self) -> Result<(), DrainageError> {
        match self {
            Self::Circular { diameter_m } => {
                if !diameter_m.is_finite() || diameter_m <= 0.0 {
                    return Err(DrainageError::input(format!(
                        "circular orifice diameter_m must be finite and > 0, got {diameter_m}"
                    )));
                }
            }
            Self::Rectangular { width_m, height_m } => {
                if !width_m.is_finite()
                    || width_m <= 0.0
                    || !height_m.is_finite()
                    || height_m <= 0.0
                {
                    return Err(DrainageError::input(format!(
                        "rectangular orifice width_m ({width_m}) and height_m ({height_m}) must be > 0"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Full opening height (`m`).
    pub fn full_height_m(self) -> f64 {
        match self {
            Self::Circular { diameter_m } => diameter_m,
            Self::Rectangular { height_m, .. } => height_m,
        }
    }

    /// Open flow area (`m²`) and wetted perimeter (`m`) at gate opening `setting` in `[0.0, 1.0]`.
    pub fn open_area_and_perimeter(self, setting: f64) -> (f64, f64) {
        let s = setting.clamp(0.0, 1.0);
        if s <= 0.0 {
            return (0.0, 0.0);
        }
        match self {
            Self::Circular { diameter_m } => {
                if s >= 1.0 - 1e-12 {
                    return (0.25 * PI * diameter_m * diameter_m, PI * diameter_m);
                }
                let r = 0.5 * diameter_m;
                let y = s * diameter_m;
                let cos_arg = ((r - y) / r).clamp(-1.0, 1.0);
                let theta = 2.0 * cos_arg.acos();
                let area = 0.5 * r * r * (theta - theta.sin());
                let chord = diameter_m * (0.5 * theta).sin();
                let perimeter = r * theta + chord;
                (area, perimeter)
            }
            Self::Rectangular { width_m, height_m } => {
                let h = s * height_m;
                (width_m * h, 2.0 * (width_m + h))
            }
        }
    }
}

/// Static specification of an orifice link connecting two nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct OrificeSpec {
    /// Unique link identifier.
    pub id: String,
    /// Upstream node identifier.
    pub from_node: String,
    /// Downstream node identifier.
    pub to_node: String,
    /// Side-wall or bottom orifice orientation.
    pub kind: OrificeKind,
    /// Circular or rectangular opening shape.
    pub shape: OrificeShape,
    /// Crest height above `from_node` invert (`m`, `>= 0`).
    pub offset_m: f64,
    /// Dimensionless orifice discharge coefficient `C_d` (`> 0`, typically `0.60..0.65`).
    pub discharge_coeff: f64,
    /// When `true`, prevents reverse flow from `to_node` to `from_node`.
    pub flap_gate: bool,
}

impl OrificeSpec {
    /// Validates orifice parameters.
    pub fn validate(&self) -> Result<(), DrainageError> {
        if self.id.trim().is_empty() {
            return Err(DrainageError::input("orifice id must not be empty"));
        }
        self.shape.validate()?;
        if !self.offset_m.is_finite()
            || self.offset_m < 0.0
            || !self.discharge_coeff.is_finite()
            || self.discharge_coeff <= 0.0
        {
            return Err(DrainageError::input(format!(
                "orifice `{}` has invalid offset_m or discharge_coeff",
                self.id
            )));
        }
        Ok(())
    }
}

/// Instantaneous hydraulic evaluation of an orifice link.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrificeHydraulics {
    /// Signed discharge (`m³/s`, positive `from_node -> to_node`).
    pub flow_m3_per_s: f64,
    /// Effective driving head `dH` (`m`).
    pub effective_head_m: f64,
    /// True when partially submerged and operating in the weir-flow transition regime.
    pub weir_flow: bool,
}

/// Evaluates circular or rectangular side/bottom orifice discharge with smooth weir transition.
///
/// Full orifice flow follows `Q = C_d * A * sqrt(2 g dH)`. When upstream head is below the
/// transition depth (crown for side orifices; critical weir-to-orifice depth for bottom orifices),
/// flow transitions continuously (`C^0`) as `H^(3/2)` weir flow with Villemonte submergence.
pub fn evaluate_orifice_flow(
    spec: &OrificeSpec,
    from_invert_m: f64,
    h_from: f64,
    h_to: f64,
    setting: f64,
    gravity: f64,
) -> OrificeHydraulics {
    let s = setting.clamp(0.0, 1.0);
    if s <= 0.0 {
        return OrificeHydraulics {
            flow_m3_per_s: 0.0,
            effective_head_m: 0.0,
            weir_flow: false,
        };
    }

    let z_crest = from_invert_m + spec.offset_m;
    let (sign, h_up, h_down) = if h_from >= h_to {
        (1.0, h_from, h_to)
    } else if spec.flap_gate {
        return OrificeHydraulics {
            flow_m3_per_s: 0.0,
            effective_head_m: 0.0,
            weir_flow: false,
        };
    } else {
        (-1.0, h_to, h_from)
    };

    let y_up = (h_up - z_crest).max(0.0);
    if y_up <= 1e-9 {
        return OrificeHydraulics {
            flow_m3_per_s: 0.0,
            effective_head_m: 0.0,
            weir_flow: false,
        };
    }

    let (area, perimeter) = spec.shape.open_area_and_perimeter(s);
    if area <= 1e-12 {
        return OrificeHydraulics {
            flow_m3_per_s: 0.0,
            effective_head_m: 0.0,
            weir_flow: false,
        };
    }

    let h_open = s * spec.shape.full_height_m();
    match spec.kind {
        OrificeKind::Side => {
            if y_up >= h_open {
                let z_mid = z_crest + 0.5 * h_open;
                let dh = (h_up - h_down.max(z_mid)).max(0.0);
                let q = spec.discharge_coeff * area * (2.0 * gravity * dh).sqrt();
                OrificeHydraulics {
                    flow_m3_per_s: sign * q,
                    effective_head_m: dh,
                    weir_flow: false,
                }
            } else {
                // Smooth C^0 weir-flow transition matching Q_orifice at y_up = h_open (dH = h_open/2).
                let f = (y_up / h_open).clamp(0.0, 1.0);
                let q_at_full = spec.discharge_coeff * area * (gravity * h_open).sqrt();
                let mut q = q_at_full * f.powf(1.5);
                let h2 = (h_down - z_crest).max(0.0);
                if h2 > 1e-9 {
                    let ratio = (h2 / y_up).clamp(0.0, 1.0);
                    q *= (1.0 - ratio.powf(1.5)).max(0.0).powf(0.385);
                }
                OrificeHydraulics {
                    flow_m3_per_s: sign * q,
                    effective_head_m: y_up,
                    weir_flow: true,
                }
            }
        }
        OrificeKind::Bottom => {
            let y_crit = if perimeter > 1e-12 {
                spec.discharge_coeff * area / (0.414 * perimeter)
            } else {
                0.0
            };
            if y_up >= y_crit {
                let dh = (h_up - h_down.max(z_crest)).max(0.0);
                let q = spec.discharge_coeff * area * (2.0 * gravity * dh).sqrt();
                OrificeHydraulics {
                    flow_m3_per_s: sign * q,
                    effective_head_m: dh,
                    weir_flow: false,
                }
            } else {
                // Smooth C^0 weir-flow transition matching Q_orifice at y_up = y_crit.
                let f = (y_up / y_crit).clamp(0.0, 1.0);
                let q_at_crit = spec.discharge_coeff * area * (2.0 * gravity * y_crit).sqrt();
                let mut q = q_at_crit * f.powf(1.5);
                let h2 = (h_down - z_crest).max(0.0);
                if h2 > 1e-9 {
                    let ratio = (h2 / y_up).clamp(0.0, 1.0);
                    q *= (1.0 - ratio.powf(1.5)).max(0.0).powf(0.385);
                }
                OrificeHydraulics {
                    flow_m3_per_s: sign * q,
                    effective_head_m: y_up,
                    weir_flow: true,
                }
            }
        }
    }
}

/// Time-varying lateral inflow hydrograph with piecewise-linear interpolation.
#[derive(Clone, Debug, PartialEq)]
pub struct InflowSeries {
    /// Series identifier.
    pub id: String,
    /// Non-decreasing `(time_s, flow_m3_per_s)` breakpoints.
    pub points: Vec<(f64, f64)>,
}

impl InflowSeries {
    /// Validates that all points are finite and timestamps are non-decreasing.
    pub fn validate(&self) -> Result<(), DrainageError> {
        let mut prev_t: Option<f64> = None;
        for &(t, q) in &self.points {
            if !t.is_finite() || !q.is_finite() {
                return Err(DrainageError::input(format!(
                    "inflow series `{}` contains non-finite value ({t}, {q})",
                    self.id
                )));
            }
            if let Some(pt) = prev_t
                && t < pt
            {
                return Err(DrainageError::input(format!(
                    "inflow series `{}` timestamps must be non-decreasing ({t} < {pt})",
                    self.id
                )));
            }
            prev_t = Some(t);
        }
        Ok(())
    }

    /// Evaluates piecewise-linear discharge (`m³/s`) at `time_s`.
    ///
    /// Returns `0.0` outside the series time span `[first_t, last_t]`.
    pub fn flow_at(&self, time_s: f64) -> f64 {
        let Some(&(t0, q0)) = self.points.first() else {
            return 0.0;
        };
        let Some(&(t_last, q_last)) = self.points.last() else {
            return 0.0;
        };
        if time_s < t0 || time_s > t_last {
            return 0.0;
        }
        if self.points.len() == 1 || (time_s - t0).abs() <= 1e-12 {
            return q0;
        }
        if (time_s - t_last).abs() <= 1e-12 {
            return q_last;
        }
        // Binary search for the first index whose timestamp > time_s.
        let idx = self.points.partition_point(|&(t, _)| t <= time_s);
        if idx == 0 {
            return q0;
        }
        if idx >= self.points.len() {
            return q_last;
        }
        let (t_lo, q_lo) = self.points[idx - 1];
        let (t_hi, q_hi) = self.points[idx];
        let span = t_hi - t_lo;
        if span <= 1e-12 {
            return q_hi;
        }
        let alpha = (time_s - t_lo) / span;
        q_lo + alpha * (q_hi - q_lo)
    }
}

/// Multipliers of a baseline inflow by month, day of the week and hour of the day.
#[derive(Clone, Debug, PartialEq)]
pub struct InflowPattern {
    /// Calendar day of simulation time zero, in days since 1970-01-01.
    pub start_day: i64,
    /// Time of day of simulation time zero (`s`).
    pub start_time_s: f64,
    /// Multipliers from January to December.
    pub monthly: [f64; 12],
    /// Multipliers from Sunday to Saturday.
    pub daily: [f64; 7],
    /// Hourly multipliers from Monday to Friday, from midnight.
    pub weekday_hourly: [f64; 24],
    /// Hourly multipliers on Saturday and Sunday, from midnight.
    pub weekend_hourly: [f64; 24],
}

impl InflowPattern {
    /// A pattern that starts at the given day and time, with every multiplier at 1.
    pub fn uniform(start_day: i64, start_time_s: f64) -> Self {
        Self {
            start_day,
            start_time_s,
            monthly: [1.0; 12],
            daily: [1.0; 7],
            weekday_hourly: [1.0; 24],
            weekend_hourly: [1.0; 24],
        }
    }

    /// Validates that the start time and all multipliers are finite.
    pub fn validate(&self) -> Result<(), DrainageError> {
        let factors = self.monthly.iter().chain(&self.daily);
        let hourly = self.weekday_hourly.iter().chain(&self.weekend_hourly);
        if !self.start_time_s.is_finite() || factors.chain(hourly).any(|f| !f.is_finite()) {
            return Err(DrainageError::input(
                "inflow pattern has a non-finite start time or multiplier",
            ));
        }
        Ok(())
    }

    /// The multiplier at simulation time `time_s`.
    pub fn factor_at(&self, time_s: f64) -> f64 {
        let clock_s = self.start_time_s + time_s;
        let day = self.start_day + (clock_s / 86_400.0).floor() as i64;
        let hour = ((clock_s.rem_euclid(86_400.0) / 3600.0) as usize).min(23);
        // 1970-01-01 was a Thursday.
        let weekday = (day + 4).rem_euclid(7) as usize;
        let hourly = if matches!(weekday, 0 | 6) {
            &self.weekend_hourly
        } else {
            &self.weekday_hourly
        };
        self.monthly[month_index(day)] * self.daily[weekday] * hourly[hour]
    }
}

/// Month of a day counted from 1970-01-01, with January as 0.
fn month_index(day: i64) -> usize {
    // Proleptic Gregorian calendar, in 400-year eras that start on 1 March of year 0.
    let day_of_era = (day + 719_468).rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let months_since_march = (5 * day_of_year + 2) / 153;
    ((months_since_march + 2) % 12) as usize
}

/// Constant baseline and/or time-varying lateral inflow attached to a network node.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeInflowSpec {
    /// Target node identifier.
    pub node_id: String,
    /// Constant baseline lateral inflow (`m³/s`).
    pub baseline_m3_per_s: f64,
    /// Optional calendar pattern that scales the baseline.
    pub baseline_pattern: Option<InflowPattern>,
    /// Scale factor applied to `series` values.
    pub scale_factor: f64,
    /// Optional time-varying hydrograph (`m³/s`).
    pub series: Option<InflowSeries>,
}

impl NodeInflowSpec {
    /// Validates baseline, scale factor, and optional hydrograph series.
    pub fn validate(&self) -> Result<(), DrainageError> {
        if self.node_id.trim().is_empty() {
            return Err(DrainageError::input("inflow node_id must not be empty"));
        }
        if !self.baseline_m3_per_s.is_finite() || !self.scale_factor.is_finite() {
            return Err(DrainageError::input(format!(
                "inflow on node `{}` has non-finite baseline or scale_factor",
                self.node_id
            )));
        }
        if let Some(series) = &self.series {
            series.validate()?;
        }
        if let Some(pattern) = &self.baseline_pattern {
            pattern.validate()?;
        }
        Ok(())
    }

    /// Evaluates total lateral inflow (`m³/s`) at `time_s`.
    pub fn flow_at(&self, time_s: f64) -> f64 {
        let ts_val = self.series.as_ref().map_or(0.0, |s| s.flow_at(time_s));
        let pattern = self.baseline_pattern.as_ref();
        let factor = pattern.map_or(1.0, |p| p.factor_at(time_s));
        self.baseline_m3_per_s * factor + self.scale_factor * ts_val
    }
}
