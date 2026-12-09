//! Analytical checks for the steady gravity pipe network design check.

use std::f64::consts::PI;

use hydr_drainage::drainage::sewer::{
    GravityPipe, Manhole, PipeCheckRule, PipeNetwork, PipeViolationKind, SewerError,
};

fn manhole(
    id: &str,
    x: f64,
    rim_elevation_m: f64,
    invert_elevation_m: f64,
    diameter_m: f64,
) -> Manhole {
    Manhole {
        id: id.to_owned(),
        x,
        y: 0.0,
        rim_elevation_m,
        invert_elevation_m,
        diameter_m,
    }
}

fn pipe(
    id: &str,
    ends: (&str, &str),
    diameter_m: f64,
    inverts: (f64, f64),
    flow: f64,
) -> GravityPipe {
    GravityPipe {
        id: id.to_owned(),
        from_manhole: ends.0.to_owned(),
        to_manhole: ends.1.to_owned(),
        diameter_m,
        manning_n: 0.013,
        upstream_invert_m: inverts.0,
        downstream_invert_m: inverts.1,
        design_flow_m3s: flow,
    }
}

#[test]
fn gravity_pipe_network_computes_manning_capacity_hgl_egl_and_passes_rules()
-> Result<(), SewerError> {
    // Two-pipe trunk sewer: MH-1 -> MH-2 -> OUT (50 m each, 1.0% slope, D = 0.60 m, n = 0.013).
    let manholes = vec![
        manhole("MH-1", 0.0, 15.0, 12.0, 1.2),
        manhole("MH-2", 50.0, 14.5, 11.5, 1.2),
        manhole("OUT", 100.0, 14.0, 11.0, 1.5),
    ];
    let pipes = vec![
        pipe("P-1", ("MH-1", "MH-2"), 0.60, (12.0, 11.5), 0.18),
        pipe("P-2", ("MH-2", "OUT"), 0.60, (11.5, 11.0), 0.30),
    ];

    let net = PipeNetwork::new(manholes, pipes)?;
    let report = net.analyze(&PipeCheckRule::default(), Some(11.35))?;

    assert!(
        report.passes_all_checks,
        "unexpected violations: {:?}",
        report.violations
    );
    assert!((report.total_length_m - 100.0).abs() < 1e-9);
    assert_eq!(report.pipe_results.len(), 2);

    // Analytical full-pipe Manning capacity for D = 0.6 m, n = 0.013, S = 0.01.
    let a_full = 0.25 * PI * 0.60 * 0.60;
    let r_full = 0.15_f64;
    let q_expected = (1.0 / 0.013) * a_full * r_full.powf(2.0 / 3.0) * 0.01_f64.sqrt();
    let p1 = &report.pipe_results[0];
    let p2 = &report.pipe_results[1];

    assert!((p1.slope - 0.01).abs() < 1e-12);
    assert!((p1.full_capacity_m3s - q_expected).abs() < 1e-9);
    assert!(p1.upstream_egl_m > p1.upstream_hgl_m);
    assert!(p1.upstream_hgl_m > p1.downstream_hgl_m);
    assert!(p1.downstream_hgl_m >= p2.upstream_hgl_m - 1e-9);
    assert!((p1.upstream_cover_m - 2.4).abs() < 1e-9);
    Ok(())
}

#[test]
fn pipe_network_detects_cover_slope_velocity_capacity_and_surcharge_violations()
-> Result<(), SewerError> {
    let manholes = vec![
        // Shallow cover: 10.7 - (10.0 + 0.3) = 0.4 m < 0.9 m.
        manhole("MH-A", 0.0, 10.7, 10.0, 1.0),
        // Slope = 0.1 / 100 = 0.001 < 0.005.
        manhole("MH-B", 100.0, 10.6, 9.9, 1.0),
    ];
    // 0.15 m³/s exceeds the D = 0.3 m capacity at 0.1% slope.
    let pipes = vec![pipe("P-BAD", ("MH-A", "MH-B"), 0.30, (10.0, 9.9), 0.15)];

    let net = PipeNetwork::new(manholes, pipes)?;
    let report = net.analyze(&PipeCheckRule::default(), Some(10.5))?;
    assert!(!report.passes_all_checks);
    let has =
        |pred: fn(&PipeViolationKind) -> bool| report.violations.iter().any(|v| pred(&v.kind));
    assert!(has(|k| matches!(k, PipeViolationKind::MinCover { .. })));
    assert!(has(|k| matches!(k, PipeViolationKind::MinSlope { .. })));
    assert!(has(|k| matches!(
        k,
        PipeViolationKind::CapacityExceeded { .. }
    )));
    assert!(has(|k| matches!(k, PipeViolationKind::Surcharged { .. })));
    Ok(())
}

#[test]
fn pipe_network_rejects_cycles() {
    let manholes = vec![
        manhole("A", 0.0, 10.0, 8.0, 1.2),
        manhole("B", 10.0, 10.0, 7.9, 1.2),
    ];
    let pipes = vec![
        pipe("P1", ("A", "B"), 0.3, (8.0, 7.9), 0.02),
        pipe("P2", ("B", "A"), 0.3, (7.9, 7.8), 0.02),
    ];
    assert!(matches!(
        PipeNetwork::new(manholes, pipes),
        Err(SewerError::InvalidNetwork(_))
    ));
}

#[test]
fn half_full_normal_depth_matches_hand_solution() -> Result<(), SewerError> {
    // A half-full circle has A = π D² / 8 and P = π D / 2, so R = D / 4 as at full bore.
    // Manning then gives V_half = V_full and Q_half = Q_full / 2. Feeding Q_full / 2 must
    // return y/D = 0.5 and V = V_full.
    //
    // D = 0.6 m, n = 0.013, S = 0.5 / 50 = 0.01:
    //   A_full = π 0.36 / 4 = 0.282743 m², R = 0.15 m, R^(2/3) = 0.282311,
    //   Q_full = 0.282743 × 0.282311 × 0.1 / 0.013 = 0.614012 m³/s,
    //   V_full = 0.614012 / 0.282743 = 2.171622 m/s.
    let a_full = 0.25 * PI * 0.6 * 0.6;
    let q_full = a_full * 0.15_f64.powf(2.0 / 3.0) * 0.01_f64.sqrt() / 0.013;
    let manholes = vec![
        manhole("MH-1", 0.0, 15.0, 12.0, 1.2),
        manhole("OUT", 50.0, 14.5, 11.5, 1.2),
    ];
    let pipes = vec![pipe(
        "P-1",
        ("MH-1", "OUT"),
        0.6,
        (12.0, 11.5),
        0.5 * q_full,
    )];

    let report = PipeNetwork::new(manholes, pipes)?.analyze(&PipeCheckRule::default(), None)?;
    let result = &report.pipe_results[0];

    assert!((result.full_capacity_m3s - 0.614_011_543_289).abs() < 1e-9);
    assert!((result.flow_depth_m / 0.6 - 0.5).abs() < 1e-9);
    assert!((result.velocity_ms - q_full / a_full).abs() < 1e-9);
    assert!((result.velocity_ms - 2.171_621_605_110).abs() < 1e-9);
    assert!((result.full_velocity_ms - result.velocity_ms).abs() < 1e-9);
    Ok(())
}
