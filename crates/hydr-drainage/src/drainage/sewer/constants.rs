//! Physical constants and limits shared by the steady-state sewer checks.

/// Standard gravitational acceleration used for velocity heads, shear, and pump power (`m/s²`).
pub const STANDARD_GRAVITY_M_PER_S2: f64 = 9.806_65;

/// Water density used for tractive shear and pump power (`kg/m³`).
pub const WATER_DENSITY_KG_PER_M3: f64 = 1000.0;

/// Largest normal depth ratio `y/D` searched below full-pipe capacity (dimensionless).
///
/// Circular-pipe Manning discharge peaks near `y/D = 0.938`. A design flow below the full-bore
/// capacity therefore has a unique normal depth in `[0, 0.938 D]`.
pub const MAX_NORMAL_DEPTH_RATIO: f64 = 0.938;

/// Comparison tolerance for length, elevation, velocity, slope, and shear checks.
pub(super) const CHECK_TOLERANCE: f64 = 1e-9;

/// Comparison tolerance for design flow against full-bore capacity (`m³/s`).
pub(super) const CAPACITY_TOLERANCE_M3_PER_S: f64 = 1e-12;
