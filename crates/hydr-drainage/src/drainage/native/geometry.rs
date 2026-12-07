//! Closed-conduit and open-channel cross-section hydraulics with continuous Preissmann slot.

use super::super::DrainageError;
use std::f64::consts::PI;

/// Conduit or open-channel cross-section shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PipeCrossSection {
    /// Circular closed pipe of interior diameter `diameter_m` (`m`, `> 0`).
    Circular {
        /// Interior pipe diameter in meters.
        diameter_m: f64,
    },
    /// Rectangular closed box conduit of interior `width_m` by `height_m` (`m`, `> 0`).
    Box {
        /// Interior width in meters.
        width_m: f64,
        /// Interior height in meters.
        height_m: f64,
    },
    /// Open rectangular channel of `bottom_width_m` and bank depth `max_depth_m` (`m`, `> 0`).
    RectangularOpen {
        /// Channel bottom width in meters.
        bottom_width_m: f64,
        /// Nominal full bank depth in meters.
        max_depth_m: f64,
    },
    /// Open trapezoidal channel with bottom width and horizontal-to-vertical side slopes.
    Trapezoidal {
        /// Channel bottom width in meters (`>= 0`).
        bottom_width_m: f64,
        /// Left bank horizontal-to-vertical side slope `z_L` (`>= 0`, e.g. `2.0` for 2H:1V).
        left_slope: f64,
        /// Right bank horizontal-to-vertical side slope `z_R` (`>= 0`, e.g. `2.0` for 2H:1V).
        right_slope: f64,
        /// Nominal full bank depth in meters (`> 0`).
        max_depth_m: f64,
    },
}

/// Hydraulic section properties at a given depth `y` (free-surface or Preissmann-slot pressurized).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConduitHydraulics {
    /// Wetted flow area `A(y)` (`m²`).
    pub area_m2: f64,
    /// Free-surface or Preissmann-slot top width `T(y)` (`m`).
    pub top_width_m: f64,
    /// Wetted perimeter `P(y)` (`m`).
    pub wetted_perimeter_m: f64,
    /// Hydraulic radius `R_h = A / P` (`m`).
    pub hydraulic_radius_m: f64,
    /// True when `y > full_depth_m` (pressurized surcharge in Preissmann slot).
    pub pressurized: bool,
}

impl PipeCrossSection {
    /// Returns `true` for closed conduits that pressurize above crown via the Preissmann slot.
    pub fn is_closed(self) -> bool {
        matches!(self, Self::Circular { .. } | Self::Box { .. })
    }

    /// Validates cross-section dimensions.
    pub fn validate(self) -> Result<(), DrainageError> {
        match self {
            Self::Circular { diameter_m } => {
                if !diameter_m.is_finite() || diameter_m <= 0.0 {
                    return Err(DrainageError::input(format!(
                        "circular conduit diameter_m must be finite and > 0, got {diameter_m}"
                    )));
                }
            }
            Self::Box { width_m, height_m } => {
                if !width_m.is_finite()
                    || width_m <= 0.0
                    || !height_m.is_finite()
                    || height_m <= 0.0
                {
                    return Err(DrainageError::input(format!(
                        "box conduit width_m ({width_m}) and height_m ({height_m}) must be > 0"
                    )));
                }
            }
            Self::RectangularOpen {
                bottom_width_m,
                max_depth_m,
            } => {
                if !bottom_width_m.is_finite()
                    || bottom_width_m <= 0.0
                    || !max_depth_m.is_finite()
                    || max_depth_m <= 0.0
                {
                    return Err(DrainageError::input(format!(
                        "open rectangular channel bottom_width_m ({bottom_width_m}) and max_depth_m ({max_depth_m}) must be > 0"
                    )));
                }
            }
            Self::Trapezoidal {
                bottom_width_m,
                left_slope,
                right_slope,
                max_depth_m,
            } => {
                if !bottom_width_m.is_finite()
                    || bottom_width_m < 0.0
                    || !left_slope.is_finite()
                    || left_slope < 0.0
                    || !right_slope.is_finite()
                    || right_slope < 0.0
                    || !max_depth_m.is_finite()
                    || max_depth_m <= 0.0
                    || (bottom_width_m == 0.0 && left_slope + right_slope == 0.0)
                {
                    return Err(DrainageError::input(format!(
                        "trapezoidal channel has invalid dimensions (b={bottom_width_m}, zL={left_slope}, zR={right_slope}, ymax={max_depth_m})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Full interior crown height or nominal bank depth (`m`).
    pub fn full_depth_m(self) -> f64 {
        match self {
            Self::Circular { diameter_m } => diameter_m,
            Self::Box { height_m, .. } => height_m,
            Self::RectangularOpen { max_depth_m, .. } | Self::Trapezoidal { max_depth_m, .. } => {
                max_depth_m
            }
        }
    }

    /// Full interior cross-sectional area (`m²`).
    pub fn full_area_m2(self) -> f64 {
        match self {
            Self::Circular { diameter_m } => 0.25 * PI * diameter_m * diameter_m,
            Self::Box { width_m, height_m } => width_m * height_m,
            Self::RectangularOpen {
                bottom_width_m,
                max_depth_m,
            } => bottom_width_m * max_depth_m,
            Self::Trapezoidal {
                bottom_width_m,
                left_slope,
                right_slope,
                max_depth_m,
            } => (bottom_width_m + 0.5 * (left_slope + right_slope) * max_depth_m) * max_depth_m,
        }
    }

    /// Full wetted perimeter (`m`).
    pub fn full_perimeter_m(self) -> f64 {
        match self {
            Self::Circular { diameter_m } => PI * diameter_m,
            Self::Box { width_m, height_m } => 2.0 * (width_m + height_m),
            Self::RectangularOpen {
                bottom_width_m,
                max_depth_m,
            } => bottom_width_m + 2.0 * max_depth_m,
            Self::Trapezoidal {
                bottom_width_m,
                left_slope,
                right_slope,
                max_depth_m,
            } => {
                let left_hyp = (1.0 + left_slope * left_slope).sqrt();
                let right_hyp = (1.0 + right_slope * right_slope).sqrt();
                bottom_width_m + max_depth_m * (left_hyp + right_hyp)
            }
        }
    }

    /// Preissmann slot width `T_s = g * A_full / c_slot²` (`m`).
    pub fn slot_width_m(self, gravity: f64, slot_celerity_m_per_s: f64) -> f64 {
        let a_full = self.full_area_m2();
        (gravity * a_full / (slot_celerity_m_per_s * slot_celerity_m_per_s)).max(1e-4)
    }

    /// Manning conveyance `K = (1 / n) * A * R_h^(2/3)` (`m³/s`) at depth `depth_m`.
    pub fn manning_conveyance(
        self,
        depth_m: f64,
        manning_n: f64,
        gravity: f64,
        slot_celerity_m_per_s: f64,
    ) -> f64 {
        if !manning_n.is_finite() || manning_n <= 0.0 {
            return 0.0;
        }
        let hyd = self.hydraulics(depth_m, gravity, slot_celerity_m_per_s);
        if hyd.area_m2 <= 0.0 || hyd.hydraulic_radius_m <= 0.0 {
            return 0.0;
        }
        (hyd.area_m2 / manning_n) * hyd.hydraulic_radius_m.powf(2.0 / 3.0)
    }

    /// Evaluates continuous hydraulics at depth `depth_m` (`>= 0`).
    ///
    /// Closed sections transition into the Preissmann surcharge slot above crown; open channels
    /// remain free-surface for all positive depths.
    pub fn hydraulics(
        self,
        depth_m: f64,
        gravity: f64,
        slot_celerity_m_per_s: f64,
    ) -> ConduitHydraulics {
        let y = depth_m.max(0.0);
        let y_full = self.full_depth_m();
        let t_slot = self.slot_width_m(gravity, slot_celerity_m_per_s);

        if y <= 1e-9 {
            let dry_top = match self {
                Self::RectangularOpen { bottom_width_m, .. } => bottom_width_m.max(t_slot),
                Self::Trapezoidal { bottom_width_m, .. } => bottom_width_m.max(t_slot),
                Self::Circular { .. } | Self::Box { .. } => t_slot,
            };
            return ConduitHydraulics {
                area_m2: 0.0,
                top_width_m: dry_top,
                wetted_perimeter_m: 0.0,
                hydraulic_radius_m: 0.0,
                pressurized: false,
            };
        }

        if self.is_closed() && y >= y_full {
            let a_full = self.full_area_m2();
            let p_full = self.full_perimeter_m();
            let extra = y - y_full;
            let area = a_full + t_slot * extra;
            // Perimeter stays at full pipe perimeter (slot walls are frictionless).
            let rh = a_full / p_full;
            return ConduitHydraulics {
                area_m2: area,
                top_width_m: t_slot,
                wetted_perimeter_m: p_full,
                hydraulic_radius_m: rh,
                pressurized: true,
            };
        }

        match self {
            Self::Circular { diameter_m } => {
                let r = 0.5 * diameter_m;
                let cos_arg = ((r - y) / r).clamp(-1.0, 1.0);
                let theta = 2.0 * cos_arg.acos();
                let area = 0.5 * r * r * (theta - theta.sin());
                let top_width = (diameter_m * (0.5 * theta).sin()).max(t_slot);
                let perimeter = r * theta;
                let rh = if perimeter > 1e-12 {
                    area / perimeter
                } else {
                    0.0
                };
                ConduitHydraulics {
                    area_m2: area,
                    top_width_m: top_width,
                    wetted_perimeter_m: perimeter,
                    hydraulic_radius_m: rh,
                    pressurized: false,
                }
            }
            Self::Box { width_m, .. } => {
                let area = width_m * y;
                let top_width = width_m.max(t_slot);
                let perimeter = width_m + 2.0 * y;
                let rh = area / perimeter;
                ConduitHydraulics {
                    area_m2: area,
                    top_width_m: top_width,
                    wetted_perimeter_m: perimeter,
                    hydraulic_radius_m: rh,
                    pressurized: false,
                }
            }
            Self::RectangularOpen { bottom_width_m, .. } => {
                let area = bottom_width_m * y;
                let top_width = bottom_width_m.max(t_slot);
                let perimeter = bottom_width_m + 2.0 * y;
                let rh = area / perimeter;
                ConduitHydraulics {
                    area_m2: area,
                    top_width_m: top_width,
                    wetted_perimeter_m: perimeter,
                    hydraulic_radius_m: rh,
                    pressurized: false,
                }
            }
            Self::Trapezoidal {
                bottom_width_m,
                left_slope,
                right_slope,
                ..
            } => {
                let avg_slope = 0.5 * (left_slope + right_slope);
                let area = (bottom_width_m + avg_slope * y) * y;
                let top_width = (bottom_width_m + (left_slope + right_slope) * y).max(t_slot);
                let left_hyp = (1.0 + left_slope * left_slope).sqrt();
                let right_hyp = (1.0 + right_slope * right_slope).sqrt();
                let perimeter = bottom_width_m + y * (left_hyp + right_hyp);
                let rh = if perimeter > 1e-12 {
                    area / perimeter
                } else {
                    0.0
                };
                ConduitHydraulics {
                    area_m2: area,
                    top_width_m: top_width,
                    wetted_perimeter_m: perimeter,
                    hydraulic_radius_m: rh,
                    pressurized: false,
                }
            }
        }
    }
}
