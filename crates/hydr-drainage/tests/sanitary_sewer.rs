//! Analytical checks for sanitary sewer design codes and pumping station sizing.

use std::f64::consts::PI;

use hydr_drainage::drainage::sewer::{
    Manhole, ManholeInflow, PeakFlowFormula, PumpingStationSpec, PumpingStationViolation,
    STANDARD_GRAVITY_M_PER_S2, SewerDesignCode, SewerError, SewerFlowConfig, SewerNetwork,
    SewerPipe, SewerPipeMaterial, SewerViolationKind, WATER_DENSITY_KG_PER_M3,
    analyze_pumping_station,
};

/// SI Hazen-Williams constant, restated independently of the engine.
const HAZEN_WILLIAMS_SI_CONST: f64 = 10.67;

fn manhole(id: &str, xy: (f64, f64), rim_elevation_m: f64, invert_elevation_m: f64) -> Manhole {
    manhole_d(id, xy, rim_elevation_m, invert_elevation_m, 1.2)
}

fn manhole_d(
    id: &str,
    xy: (f64, f64),
    rim_elevation_m: f64,
    invert_elevation_m: f64,
    diameter_m: f64,
) -> Manhole {
    Manhole {
        id: id.to_owned(),
        x: xy.0,
        y: xy.1,
        rim_elevation_m,
        invert_elevation_m,
        diameter_m,
    }
}

fn sewer(
    id: &str,
    ends: (&str, &str),
    diameter_m: f64,
    material: SewerPipeMaterial,
    inverts: (f64, f64),
) -> SewerPipe {
    SewerPipe {
        id: id.to_owned(),
        from_manhole: ends.0.to_owned(),
        to_manhole: ends.1.to_owned(),
        diameter_m,
        material,
        upstream_invert_m: inverts.0,
        downstream_invert_m: inverts.1,
    }
}

fn inflow(manhole_id: &str, population_equivalent: f64, point_flow_l_s: f64) -> ManholeInflow {
    ManholeInflow {
        manhole_id: manhole_id.to_owned(),
        population_equivalent,
        point_flow_l_s,
    }
}

fn duty_station() -> PumpingStationSpec {
    PumpingStationSpec {
        pump_flow_m3s: 0.040,     // 40 L/s
        max_starts_per_hour: 6.0, // T_cycle_min = 600 s => V = 0.04 * 600 / 4 = 6.0 m3
        static_lift_m: 12.0,
        rising_main_length_m: 500.0,
        rising_main_diameter_m: 0.200,
        rising_main_material: SewerPipeMaterial::DuctileIron, // C = 130
        minor_loss_k_total: 4.5,
        pump_efficiency: 0.72,
        motor_efficiency: 0.92,
        duty_pumps: 1,
        standby_pumps: 1,
        min_velocity_ms: 0.8,
        max_velocity_ms: 2.5,
    }
}

fn single_pipe_manholes() -> Vec<Manhole> {
    vec![
        manhole("MH-1", (0.0, 0.0), 15.0, 12.5),
        manhole("OUT", (50.0, 0.0), 14.5, 12.0),
    ]
}

fn single_pipe() -> Vec<SewerPipe> {
    vec![sewer(
        "S-1",
        ("MH-1", "OUT"),
        0.225,
        SewerPipeMaterial::Vcp,
        (12.5, 12.0),
    )]
}

#[test]
fn peak_flow_formulas_match_analytical_values() -> Result<(), SewerError> {
    let harmon = PeakFlowFormula::Harmon {
        min_pff: 1.5,
        max_pff: 4.0,
    };
    harmon.validate()?;
    // P = 9,000 => P_thousands = 9.0 => 1 + 14 / (4 + 3) = 3.0
    assert!((harmon.peak_factor(9_000.0) - 3.0).abs() < 1e-12);
    // Very small PE clamps at max_pff = 4.0
    assert!((harmon.peak_factor(10.0) - 4.0).abs() < 1e-12);
    // Very large PE clamps at min_pff = 1.5
    assert!((harmon.peak_factor(10_000_000.0) - 1.5).abs() < 1e-12);

    let babbitt = PeakFlowFormula::Babbitt {
        min_pff: 1.5,
        max_pff: 5.0,
    };
    babbitt.validate()?;
    // P = 32,000 => P_thousands = 32.0 => 32^0.2 = 2.0 => 5 / 2 = 2.5
    assert!((babbitt.peak_factor(32_000.0) - 2.5).abs() < 1e-12);
    // Zero PE clamps to max_pff
    assert!((babbitt.peak_factor(0.0) - 5.0).abs() < 1e-12);

    let power_law = PeakFlowFormula::PowerLaw {
        coeff: 4.7,
        exponent: -0.11,
        min_pff: 1.0,
        max_pff: 4.7,
    };
    power_law.validate()?;
    // P = 10,000 => P_thousands = 10 => 4.7 * 10^-0.11
    let expected_power_law = 4.7 * 10.0_f64.powf(-0.11);
    assert!((power_law.peak_factor(10_000.0) - expected_power_law).abs() < 1e-12);
    // P = 1,000 => P_thousands = 1 => 4.7
    assert!((power_law.peak_factor(1_000.0) - 4.7).abs() < 1e-12);

    let fixed = PeakFlowFormula::FixedFactor(6.0);
    fixed.validate()?;
    assert!((fixed.peak_factor(500.0) - 6.0).abs() < 1e-12);
    assert!((fixed.peak_factor(50_000.0) - 6.0).abs() < 1e-12);
    Ok(())
}

#[test]
fn branching_gravity_sewer_routes_pe_hydraulics_shear_and_backdrops_across_codes()
-> Result<(), SewerError> {
    // Branching network:
    //   MH-1 (PE=600) --S-1 (50m)--> MH-3 (PE=400) --S-3 (60m)--> OUT
    //   MH-2 (PE=500) --S-2 (50m)--> MH-3 (arrives 0.80m above MH-3 outlet -> backdrop)
    let manholes = vec![
        manhole("MH-1", (0.0, 0.0), 15.0, 12.50),
        manhole("MH-2", (50.0, 50.0), 15.8, 13.30),
        manhole("MH-3", (50.0, 0.0), 14.6, 12.00),
        manhole_d("OUT", (110.0, 0.0), 14.0, 11.40, 1.5),
    ];
    let pipes = vec![
        // Slope = 1% (1:100).
        sewer(
            "S-1",
            ("MH-1", "MH-3"),
            0.225,
            SewerPipeMaterial::Vcp,
            (12.50, 12.00),
        ),
        // Arrives 0.80 m above the MH-3 outlet invert 12.00 -> backdrop.
        sewer(
            "S-2",
            ("MH-2", "MH-3"),
            0.225,
            SewerPipeMaterial::Upvc,
            (13.30, 12.80),
        ),
        // Slope = 1% (1:100).
        sewer(
            "S-3",
            ("MH-3", "OUT"),
            0.300,
            SewerPipeMaterial::Vcp,
            (12.00, 11.40),
        ),
    ];
    let inflows = vec![
        inflow("MH-1", 600.0, 0.0),
        inflow("MH-2", 500.0, 0.0),
        inflow("MH-3", 400.0, 2.0),
    ];

    let net = SewerNetwork::new(manholes, pipes, inflows)?;

    for code in [
        SewerDesignCode::en_752(),
        SewerDesignCode::ten_states_us(),
        SewerDesignCode::msig_vol3(),
    ] {
        let report = net.analyze(&code, None)?;
        assert!(
            report.passes_all_checks,
            "expected clean pass for {}, got violations: {:?}",
            code.name, report.violations
        );
        assert_eq!(report.pipe_schedule.len(), 3);
        assert_eq!(report.manhole_schedule.len(), 4);
        assert!((report.total_pe - 1500.0).abs() < 1e-9);
        assert!((report.total_length_m - 160.0).abs() < 1e-9);

        // Cumulative PE routing down the branching network.
        let s1 = &report.pipe_schedule[0];
        let s2 = &report.pipe_schedule[1];
        let s3 = &report.pipe_schedule[2];
        assert!((s1.cumulative_pe - 600.0).abs() < 1e-9);
        assert!((s2.cumulative_pe - 500.0).abs() < 1e-9);
        assert!((s3.cumulative_pe - 1500.0).abs() < 1e-9);
        assert!((s3.cumulative_length_m - 160.0).abs() < 1e-9);
        assert!((s3.point_flow_m3s - 0.002).abs() < 1e-12);
        assert!((report.outfall_pwwf_m3s - s3.pwwf_m3s).abs() < 1e-12);

        // Analytical tractive shear tau = rho * g * R * S.
        let expected_tau =
            WATER_DENSITY_KG_PER_M3 * STANDARD_GRAVITY_M_PER_S2 * s3.hydraulic_radius_m * s3.slope;
        assert!((s3.tractive_shear_pa - expected_tau).abs() < 1e-9);
        assert!(s3.tractive_shear_pa >= code.min_tractive_shear_pa);
        assert!(s3.depth_ratio_d_over_d > 0.0);
        assert!(s3.depth_ratio_d_over_d <= code.max_depth_ratio_d_over_d);
        assert!(s3.velocity_ms >= code.min_velocity_ms);
        assert_eq!(s3.slope_one_in.map(f64::round), Some(100.0));

        // Backdrop at MH-3 (drop = 0.80 m >= 0.60 / 0.61 m).
        assert_eq!(report.backdrop_manholes, vec!["MH-3".to_owned()]);
        let mh3 = &report.manhole_schedule[2];
        assert!(mh3.requires_backdrop);
        assert!((mh3.max_incoming_drop_m - 0.80).abs() < 1e-9);
    }
    Ok(())
}

#[test]
fn gravity_sewer_detects_spacing_diameter_shear_velocity_and_depth_violations()
-> Result<(), SewerError> {
    // 110 m span (> 90 m EN 752 and > 100 m MSIG, < 120 m Ten States),
    // flat slope (0.05%) with 150 mm diameter (< 225 mm MSIG).
    let manholes = vec![
        manhole("MH-A", (0.0, 0.0), 12.0, 10.0),
        // Slope = 0.055 / 110 = 0.0005 (1:2000).
        manhole("MH-B", (110.0, 0.0), 12.0, 9.945),
    ];
    let pipes = vec![sewer(
        "S-FLAT",
        ("MH-A", "MH-B"),
        0.150,
        SewerPipeMaterial::Vcp,
        (10.0, 9.945),
    )];
    let inflows = vec![inflow("MH-A", 800.0, 0.0)];

    let net = SewerNetwork::new(manholes, pipes, inflows)?;

    let msig_report = net.analyze(&SewerDesignCode::msig_vol3(), None)?;
    assert!(!msig_report.passes_all_checks);
    let has = |pred: fn(&SewerViolationKind) -> bool| {
        msig_report.violations.iter().any(|v| pred(&v.kind))
    };
    assert!(has(|k| matches!(k, SewerViolationKind::MinDiameter { .. })));
    assert!(has(|k| matches!(
        k,
        SewerViolationKind::MaxManholeSpacing { .. }
    )));
    assert!(has(|k| matches!(
        k,
        SewerViolationKind::MinTractiveShear { .. }
    )));
    assert!(has(|k| matches!(k, SewerViolationKind::MinVelocity { .. })));
    assert!(has(|k| matches!(
        k,
        SewerViolationKind::MaxDepthRatio { .. }
    )));

    // Ten States allows 120 m spacing, so 110 m must not trigger MaxManholeSpacing.
    let us_report = net.analyze(&SewerDesignCode::ten_states_us(), None)?;
    assert!(
        !us_report
            .violations
            .iter()
            .any(|v| matches!(v.kind, SewerViolationKind::MaxManholeSpacing { .. }))
    );
    Ok(())
}

#[test]
fn custom_design_code_builder_applies_jurisdiction_overrides() -> Result<(), SewerError> {
    let custom = SewerDesignCode::custom(
        "Custom Regional Code",
        SewerFlowConfig {
            per_capita_l_per_day: 250.0,
            peak_formula: PeakFlowFormula::Babbitt {
                min_pff: 1.5,
                max_pff: 4.5,
            },
            infiltration_l_per_s_per_km: 0.1,
        },
    )
    .with_max_depth_ratio(0.80)
    .with_velocity_bounds(0.65, 3.5)
    .with_min_tractive_shear(1.5)
    .with_min_public_diameter(0.180)
    .with_cover_bounds(1.0, 5.0)
    .with_max_manhole_spacing(85.0)
    .with_backdrop_drop_threshold(0.50);

    custom.validate()?;
    assert_eq!(custom.name, "Custom Regional Code");
    assert!((custom.max_manhole_spacing_m - 85.0).abs() < 1e-12);
    assert!((custom.backdrop_drop_threshold_m - 0.50).abs() < 1e-12);
    Ok(())
}

#[test]
fn pumping_station_matches_analytical_hazen_williams_wet_well_and_power() -> Result<(), SewerError>
{
    let spec = duty_station();
    let report = analyze_pumping_station(&spec)?;
    assert!(
        report.passes_all_checks,
        "unexpected violations: {:?}",
        report.violations
    );

    let expected_area = 0.25 * PI * 0.200 * 0.200;
    let expected_v = 0.040 / expected_area;
    let expected_hf = HAZEN_WILLIAMS_SI_CONST * 500.0 * 0.040_f64.powf(1.852)
        / (130.0_f64.powf(1.852) * 0.200_f64.powf(4.8704));
    let expected_hm = 4.5 * expected_v * expected_v / (2.0 * STANDARD_GRAVITY_M_PER_S2);
    let expected_tdh = 12.0 + expected_hf + expected_hm;
    let expected_hyd_kw =
        WATER_DENSITY_KG_PER_M3 * STANDARD_GRAVITY_M_PER_S2 * 0.040 * expected_tdh / 1000.0;
    let expected_shaft_kw = expected_hyd_kw / 0.72;
    let expected_motor_kw = expected_shaft_kw / 0.92;

    assert!((report.min_cycle_time_s - 600.0).abs() < 1e-12);
    assert!((report.wet_well_working_volume_m3 - 6.0).abs() < 1e-12);
    assert!((report.rising_main_velocity_ms - expected_v).abs() < 1e-12);
    assert!((report.friction_headloss_m - expected_hf).abs() < 1e-12);
    assert!((report.minor_headloss_m - expected_hm).abs() < 1e-12);
    assert!((report.total_dynamic_head_m - expected_tdh).abs() < 1e-12);
    assert!((report.hydraulic_power_kw - expected_hyd_kw).abs() < 1e-12);
    assert!((report.pump_shaft_power_kw - expected_shaft_kw).abs() < 1e-12);
    assert!((report.motor_input_power_kw - expected_motor_kw).abs() < 1e-12);
    assert!((report.per_pump_brake_power_kw - expected_shaft_kw).abs() < 1e-12);
    assert!((report.per_pump_input_power_kw - expected_motor_kw).abs() < 1e-12);
    assert!((report.total_installed_power_kw - 2.0 * expected_motor_kw).abs() < 1e-12);

    // 2 duty + 1 standby: working volume uses single-pump flow, per-pump powers divide by 2.
    let multi_spec = PumpingStationSpec {
        duty_pumps: 2,
        standby_pumps: 1,
        ..spec
    };
    let multi_report = analyze_pumping_station(&multi_spec)?;
    assert!((multi_report.wet_well_working_volume_m3 - 3.0).abs() < 1e-12);
    assert!((multi_report.per_pump_brake_power_kw - expected_shaft_kw / 2.0).abs() < 1e-12);
    assert!((multi_report.per_pump_input_power_kw - expected_motor_kw / 2.0).abs() < 1e-12);
    assert!((multi_report.total_installed_power_kw - 1.5 * expected_motor_kw).abs() < 1e-12);
    Ok(())
}

#[test]
fn rising_main_hazen_williams_headloss_matches_hand_value() -> Result<(), SewerError> {
    // Q = 0.040 m³/s, L = 500 m, C = 130 (ductile iron), D = 0.200 m:
    //   Q^1.852 = 0.0025764, C^1.852 = 8222.86, D^4.8704 = 3.94218e-4,
    //   h_f = 10.67 × 500 × 0.0025764 / (8222.86 × 3.94218e-4)
    //       = 13.74515 / 3.241601 = 4.240235 m.
    let report = analyze_pumping_station(&duty_station())?;
    assert!((report.friction_headloss_m - 4.240_235_213_364).abs() < 1e-9);

    // Independent cross-check with the velocity form V = 0.849 C R^0.63 S^0.54:
    //   V = 0.04 / (π 0.01) = 1.273240 m/s, R = D / 4 = 0.05 m, R^0.63 = 0.151479,
    //   S = (1.273240 / (0.849 × 130 × 0.151479))^(1 / 0.54) = 0.0761567^1.85185 = 0.0084935,
    //   h_f = 500 S = 4.24677 m. The two forms differ only by rounding of their
    //   constants (about 0.15%).
    let velocity_ratio = 1.273_239_544_735 / (0.849 * 130.0 * 0.05_f64.powf(0.63));
    let velocity_form_hf = 500.0 * velocity_ratio.powf(1.0 / 0.54);
    assert!((velocity_form_hf - 4.246_771).abs() < 1e-5);
    assert!((report.friction_headloss_m / velocity_form_hf - 1.0).abs() < 5e-3);
    Ok(())
}

#[test]
fn pumping_station_flags_low_velocity_septicity_and_high_velocity_surge() -> Result<(), SewerError>
{
    let low_v_spec = PumpingStationSpec {
        pump_flow_m3s: 0.015,
        max_starts_per_hour: 10.0,
        static_lift_m: 8.0,
        rising_main_length_m: 300.0,
        rising_main_diameter_m: 0.250, // v ~ 0.305 m/s < 0.8 m/s
        rising_main_material: SewerPipeMaterial::Hdpe,
        minor_loss_k_total: 3.0,
        pump_efficiency: 0.70,
        motor_efficiency: 0.90,
        duty_pumps: 1,
        standby_pumps: 1,
        min_velocity_ms: 0.8,
        max_velocity_ms: 2.5,
    };
    let low_report = analyze_pumping_station(&low_v_spec)?;
    assert!(!low_report.passes_all_checks);
    assert!(
        low_report
            .violations
            .iter()
            .any(|v| matches!(v, PumpingStationViolation::LowVelocity { .. }))
    );

    let high_v_spec = PumpingStationSpec {
        pump_flow_m3s: 0.060,
        rising_main_diameter_m: 0.150, // v ~ 3.395 m/s > 2.5 m/s
        ..low_v_spec
    };
    let high_report = analyze_pumping_station(&high_v_spec)?;
    assert!(!high_report.passes_all_checks);
    assert!(
        high_report
            .violations
            .iter()
            .any(|v| matches!(v, PumpingStationViolation::HighVelocity { .. }))
    );
    Ok(())
}

#[test]
fn sumped_manhole_floor_does_not_falsely_trigger_backdrop() -> Result<(), SewerError> {
    // MH-2 has a 1.0 m deep sump (floor invert 11.00 m), while its outgoing pipe invert
    // is 12.00 m and the incoming pipe arrives at 12.10 m (actual drop = 0.10 m < 0.60 m).
    let manholes = vec![
        manhole("MH-1", (0.0, 0.0), 15.0, 12.60),
        manhole("MH-2", (50.0, 0.0), 14.5, 11.00),
        manhole("OUT", (100.0, 0.0), 14.0, 11.50),
    ];
    let pipes = vec![
        // Arrives 0.10 m above the outgoing invert 12.00.
        sewer(
            "S-1",
            ("MH-1", "MH-2"),
            0.225,
            SewerPipeMaterial::Vcp,
            (12.60, 12.10),
        ),
        sewer(
            "S-2",
            ("MH-2", "OUT"),
            0.225,
            SewerPipeMaterial::Vcp,
            (12.00, 11.50),
        ),
    ];
    let inflows = vec![inflow("MH-1", 500.0, 0.0)];

    let net = SewerNetwork::new(manholes, pipes, inflows)?;
    let report = net.analyze(&SewerDesignCode::en_752(), None)?;
    assert!(report.backdrop_manholes.is_empty());
    let mh2 = &report.manhole_schedule[1];
    assert!(!mh2.requires_backdrop);
    assert!((mh2.max_incoming_drop_m - 0.10).abs() < 1e-9);
    Ok(())
}

#[test]
fn analyze_rejects_invalid_inflows_from_direct_struct_construction() {
    let bad_inflows = [
        inflow("MH-1", -10.0, 0.0),
        inflow("MH-1", f64::NAN, 0.0),
        inflow("MH-1", f64::INFINITY, 0.0),
        inflow("MH-1", 100.0, -1.5),
        inflow("MH-1", 100.0, f64::NAN),
    ];

    let code = SewerDesignCode::en_752();
    for bad in bad_inflows {
        let net = SewerNetwork {
            manholes: single_pipe_manholes(),
            pipes: single_pipe(),
            inflows: vec![bad],
        };
        let result = net.analyze(&code, None);
        assert!(
            matches!(result, Err(SewerError::InvalidInflow(_))),
            "expected InvalidInflow error, got {result:?}"
        );
    }
}

#[test]
fn terminal_outfall_local_inflow_is_included_in_outfall_pwwf() -> Result<(), SewerError> {
    let inflows = vec![inflow("MH-1", 600.0, 0.0), inflow("OUT", 400.0, 3.0)];
    let net = SewerNetwork::new(single_pipe_manholes(), single_pipe(), inflows)?;
    for code in [SewerDesignCode::en_752(), SewerDesignCode::ten_states_us()] {
        let report = net.analyze(&code, None)?;
        assert!((report.total_pe - 1000.0).abs() < 1e-9);
        let s1_pwwf = report.pipe_schedule[0].pwwf_m3s;
        let local_adwf = code.flow_config.adwf_m3s(400.0);
        let local_pff = code.flow_config.peak_formula.peak_factor(1000.0);
        let expected_outfall_pwwf = s1_pwwf + local_adwf * local_pff + 3.0 / 1000.0;
        assert!((report.outfall_pwwf_m3s - expected_outfall_pwwf).abs() < 1e-12);
    }
    Ok(())
}
