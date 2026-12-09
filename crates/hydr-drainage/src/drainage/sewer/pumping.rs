//! Sewage pumping station wet well, Hazen-Williams rising main, head, and power sizing.

use super::super::native::PipeCrossSection;
use super::constants::{CHECK_TOLERANCE, STANDARD_GRAVITY_M_PER_S2, WATER_DENSITY_KG_PER_M3};
use super::design_code::SewerPipeMaterial;
use super::error::SewerError;

/// SI Hazen-Williams constant in `h_f = 10.67 L Q^1.852 / (C^1.852 D^4.8704)` (`m`, `m³/s`).
const HAZEN_WILLIAMS_SI_COEFFICIENT: f64 = 10.67;
/// Hazen-Williams flow and roughness exponent (dimensionless).
const HAZEN_WILLIAMS_FLOW_EXPONENT: f64 = 1.852;
/// Hazen-Williams diameter exponent (dimensionless).
const HAZEN_WILLIAMS_DIAMETER_EXPONENT: f64 = 4.8704;

/// Sewage pumping station and pressure rising main specification.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PumpingStationSpec {
    /// Total station duty discharge `Q_pump` (`m³/s`, `> 0`).
    pub pump_flow_m3s: f64,
    /// Maximum pump starts per hour (`1/h`, `> 0`, typically `6` to `12`).
    pub max_starts_per_hour: f64,
    /// Static lift from wet-well low water level to discharge (`m`, `>= 0`).
    pub static_lift_m: f64,
    /// Rising main length (`m`, `> 0`).
    pub rising_main_length_m: f64,
    /// Rising main internal diameter (`m`, `> 0`).
    pub rising_main_diameter_m: f64,
    /// Rising main material supplying Hazen-Williams `C`.
    pub rising_main_material: SewerPipeMaterial,
    /// Total minor loss coefficient `ΣK` for bends, valves, and exit (dimensionless, `>= 0`).
    pub minor_loss_k_total: f64,
    /// Pump hydraulic efficiency (dimensionless, `(0, 1]`, e.g. `0.70`).
    pub pump_efficiency: f64,
    /// Motor efficiency (dimensionless, `(0, 1]`, e.g. `0.90`).
    pub motor_efficiency: f64,
    /// Duty pumps running together (`>= 1`).
    pub duty_pumps: u32,
    /// Installed standby pumps.
    pub standby_pumps: u32,
    /// Minimum rising main velocity against settling and septicity (`m/s`, typically `0.8`).
    pub min_velocity_ms: f64,
    /// Maximum rising main velocity against surge (`m/s`, typically `2.5`).
    pub max_velocity_ms: f64,
}

/// Rising main velocity violation in a [`PumpingStationReport`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "kind", rename_all = "snake_case"))]
pub enum PumpingStationViolation {
    /// Velocity falls below `min_velocity_ms` (solids deposition and septicity risk).
    LowVelocity {
        /// Rising main velocity (`m/s`).
        actual_ms: f64,
        /// Minimum velocity (`m/s`).
        min_ms: f64,
    },
    /// Velocity exceeds `max_velocity_ms` (friction and water-hammer surge risk).
    HighVelocity {
        /// Rising main velocity (`m/s`).
        actual_ms: f64,
        /// Maximum velocity (`m/s`).
        max_ms: f64,
    },
}

/// Sizing and hydraulic performance of a pumping station and rising main.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PumpingStationReport {
    /// Minimum pump cycle period `3600 / max_starts_per_hour` (`s`).
    pub min_cycle_time_s: f64,
    /// Wet-well working volume per pump cycle band `(Q_pump / duty_pumps) T_cycle / 4` (`m³`).
    pub wet_well_working_volume_m3: f64,
    /// Rising main internal area (`m²`).
    pub rising_main_area_m2: f64,
    /// Rising main velocity (`m/s`).
    pub rising_main_velocity_ms: f64,
    /// Hazen-Williams roughness `C` used (dimensionless).
    pub hazen_williams_c: f64,
    /// Hazen-Williams friction loss `10.67 L Q^1.852 / (C^1.852 D^4.8704)` (`m`).
    pub friction_headloss_m: f64,
    /// Minor loss `ΣK v² / 2g` (`m`).
    pub minor_headloss_m: f64,
    /// Total dynamic head `static lift + friction + minor` (`m`).
    pub total_dynamic_head_m: f64,
    /// Water power `ρ g Q TDH / 1000` (`kW`).
    pub hydraulic_power_kw: f64,
    /// Total shaft power `hydraulic_power_kw / pump_efficiency` (`kW`).
    pub pump_shaft_power_kw: f64,
    /// Total motor input power `pump_shaft_power_kw / motor_efficiency` (`kW`).
    pub motor_input_power_kw: f64,
    /// Shaft power per duty pump (`kW`).
    pub per_pump_brake_power_kw: f64,
    /// Motor input power per duty pump (`kW`).
    pub per_pump_input_power_kw: f64,
    /// Installed motor input power over duty and standby pumps (`kW`).
    pub total_installed_power_kw: f64,
    /// Rising main velocity violations.
    pub violations: Vec<PumpingStationViolation>,
    /// `true` when `violations` is empty.
    pub passes_all_checks: bool,
}

/// Sizes a pumping station wet well and rising main.
///
/// Computes the working volume, Hazen-Williams friction loss, minor losses, total dynamic head,
/// hydraulic, shaft, and motor power, and checks rising main velocity bounds.
pub fn analyze_pumping_station(
    spec: &PumpingStationSpec,
) -> Result<PumpingStationReport, SewerError> {
    validate_spec(spec)?;
    let duty_pumps = f64::from(spec.duty_pumps);
    let min_cycle_time_s = 3600.0 / spec.max_starts_per_hour;
    let wet_well_working_volume_m3 = (spec.pump_flow_m3s / duty_pumps) * min_cycle_time_s / 4.0;

    let diameter_m = spec.rising_main_diameter_m;
    let rising_main_area_m2 = PipeCrossSection::Circular { diameter_m }.full_area_m2();
    let rising_main_velocity_ms = spec.pump_flow_m3s / rising_main_area_m2;
    let hazen_williams_c = spec.rising_main_material.hazen_williams_c();
    let friction_headloss_m = hazen_williams_headloss_m(
        spec.rising_main_length_m,
        spec.pump_flow_m3s,
        hazen_williams_c,
        diameter_m,
    );
    let minor_headloss_m =
        spec.minor_loss_k_total * rising_main_velocity_ms * rising_main_velocity_ms
            / (2.0 * STANDARD_GRAVITY_M_PER_S2);
    let total_dynamic_head_m = spec.static_lift_m + friction_headloss_m + minor_headloss_m;

    let hydraulic_power_kw = (WATER_DENSITY_KG_PER_M3
        * STANDARD_GRAVITY_M_PER_S2
        * spec.pump_flow_m3s
        * total_dynamic_head_m)
        / 1000.0;
    let pump_shaft_power_kw = hydraulic_power_kw / spec.pump_efficiency;
    let motor_input_power_kw = pump_shaft_power_kw / spec.motor_efficiency;
    let per_pump_input_power_kw = motor_input_power_kw / duty_pumps;
    let installed_pumps = f64::from(spec.duty_pumps.saturating_add(spec.standby_pumps));

    let mut violations = Vec::new();
    if rising_main_velocity_ms < spec.min_velocity_ms - CHECK_TOLERANCE {
        violations.push(PumpingStationViolation::LowVelocity {
            actual_ms: rising_main_velocity_ms,
            min_ms: spec.min_velocity_ms,
        });
    }
    if rising_main_velocity_ms > spec.max_velocity_ms + CHECK_TOLERANCE {
        violations.push(PumpingStationViolation::HighVelocity {
            actual_ms: rising_main_velocity_ms,
            max_ms: spec.max_velocity_ms,
        });
    }
    let passes_all_checks = violations.is_empty();
    Ok(PumpingStationReport {
        min_cycle_time_s,
        wet_well_working_volume_m3,
        rising_main_area_m2,
        rising_main_velocity_ms,
        hazen_williams_c,
        friction_headloss_m,
        minor_headloss_m,
        total_dynamic_head_m,
        hydraulic_power_kw,
        pump_shaft_power_kw,
        motor_input_power_kw,
        per_pump_brake_power_kw: pump_shaft_power_kw / duty_pumps,
        per_pump_input_power_kw,
        total_installed_power_kw: per_pump_input_power_kw * installed_pumps,
        violations,
        passes_all_checks,
    })
}

/// SI Hazen-Williams friction loss (`m`) over `length_m` for flow `flow_m3s` in a full pipe of
/// roughness `c` and diameter `diameter_m`.
fn hazen_williams_headloss_m(length_m: f64, flow_m3s: f64, c: f64, diameter_m: f64) -> f64 {
    HAZEN_WILLIAMS_SI_COEFFICIENT * length_m * flow_m3s.powf(HAZEN_WILLIAMS_FLOW_EXPONENT)
        / (c.powf(HAZEN_WILLIAMS_FLOW_EXPONENT) * diameter_m.powf(HAZEN_WILLIAMS_DIAMETER_EXPONENT))
}

fn validate_spec(spec: &PumpingStationSpec) -> Result<(), SewerError> {
    spec.rising_main_material.validate()?;
    let positive = |value: f64| value.is_finite() && value > 0.0;
    let non_negative = |value: f64| value.is_finite() && value >= 0.0;
    let fraction = |value: f64| positive(value) && value <= 1.0;
    let checks = [
        (
            positive(spec.pump_flow_m3s),
            "pump_flow_m3s must be finite and > 0",
        ),
        (
            positive(spec.max_starts_per_hour),
            "max_starts_per_hour must be finite and > 0",
        ),
        (
            non_negative(spec.static_lift_m),
            "static_lift_m must be finite and >= 0",
        ),
        (
            positive(spec.rising_main_length_m),
            "rising_main_length_m must be finite and > 0",
        ),
        (
            positive(spec.rising_main_diameter_m),
            "rising_main_diameter_m must be finite and > 0",
        ),
        (
            non_negative(spec.minor_loss_k_total),
            "minor_loss_k_total must be finite and >= 0",
        ),
        (
            fraction(spec.pump_efficiency),
            "pump_efficiency must be in (0, 1]",
        ),
        (
            fraction(spec.motor_efficiency),
            "motor_efficiency must be in (0, 1]",
        ),
        (spec.duty_pumps >= 1, "duty_pumps must be at least 1"),
        (
            non_negative(spec.min_velocity_ms)
                && spec.max_velocity_ms.is_finite()
                && spec.max_velocity_ms >= spec.min_velocity_ms,
            "rising main velocity bounds must be finite with 0 <= min_velocity_ms <= max_velocity_ms",
        ),
    ];
    match checks.iter().find(|(ok, _)| !ok) {
        Some((_, message)) => Err(SewerError::InvalidPumpingStation((*message).to_owned())),
        None => Ok(()),
    }
}
