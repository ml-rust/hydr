//! Analytical and continuity verification tests for Stage 4A pure-Rust native drainage solver.

use hydr_drainage::drainage::{
    InflowSeries, NativeDrainageModel, NativePipeConfig, NativePipeNetwork, NativePipeNetworkSpec,
    NodeInflowSpec, OrificeKind, OrificeShape, OrificeSpec, PipeConduitSpec, PipeCrossSection,
    PipeNodeKind, PipeNodeSpec, PipeOutfallBoundary, WeirKind, WeirSpec, evaluate_orifice_flow,
    evaluate_weir_flow, parse_swmm_inp,
};
use std::f64::consts::PI;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const G: f64 = 9.81;

#[test]
fn manning_normal_depth_rectangular_open_channel() -> TestResult {
    let b = 2.0_f64;
    let max_depth = 2.5_f64;
    let n = 0.015_f64;
    let length = 100.0_f64;
    let slope = 0.002_f64;
    let y_n = 0.8_f64;

    // Exact analytical Manning discharge for rectangular open channel.
    let area = b * y_n;
    let perimeter = b + 2.0 * y_n;
    let rh = area / perimeter;
    let q_exact = (1.0 / n) * area * rh.powf(2.0 / 3.0) * slope.sqrt();

    let z_out = 10.0;
    let z_in = z_out + slope * length;
    let spec = NativePipeNetworkSpec {
        vertical_datum: "LOCAL".to_string(),
        nodes: vec![
            PipeNodeSpec {
                id: "J_UP".to_string(),
                invert_m: z_in,
                initial_depth_m: y_n * 0.7,
                kind: PipeNodeKind::Junction {
                    max_depth_m: 3.0,
                    surcharge_depth_m: 0.0,
                    shaft_area_m2: 2.0,
                    ponding_area_m2: 0.0,
                },
            },
            PipeNodeSpec {
                id: "OUT".to_string(),
                invert_m: z_out,
                initial_depth_m: y_n,
                kind: PipeNodeKind::Outfall {
                    boundary: PipeOutfallBoundary::FixedStage(z_out + y_n),
                },
            },
        ],
        conduits: vec![PipeConduitSpec {
            id: "CH_RECT".to_string(),
            from_node: "J_UP".to_string(),
            to_node: "OUT".to_string(),
            length_m: length,
            section: PipeCrossSection::RectangularOpen {
                bottom_width_m: b,
                max_depth_m: max_depth,
            },
            manning_n: n,
            in_offset_m: 0.0,
            out_offset_m: 0.0,
            initial_flow_m3_per_s: q_exact * 0.5,
        }],
        weirs: Vec::new(),
        orifices: Vec::new(),
        inflows: Vec::new(),
        config: NativePipeConfig {
            gravity: G,
            max_substep_s: 0.25,
            ..NativePipeConfig::default()
        },
    };

    let mut net = NativePipeNetwork::new(spec)?;
    let j_up = net.node_index("J_UP").ok_or("missing J_UP")?;
    let state = net.trial_to(400.0, &[(j_up, q_exact)], &[])?.accept();

    let y_sim = state.nodes[0].depth_m;
    let q_sim = state.conduits[0].flow_m3_per_s;
    let depth_err = (y_sim - y_n).abs() / y_n;
    let flow_err = (q_sim - q_exact).abs() / q_exact;

    assert!(
        depth_err < 0.005,
        "rectangular Manning depth error {:.4}% >= 0.5% (sim={y_sim:.6}, exact={y_n:.6})",
        depth_err * 100.0
    );
    assert!(
        flow_err < 0.005,
        "rectangular Manning flow error {:.4}% >= 0.5% (sim={q_sim:.6}, exact={q_exact:.6})",
        flow_err * 100.0
    );
    assert!(!state.nodes[0].surcharged);
    assert!(!state.conduits[0].pressurized);
    Ok(())
}

#[test]
fn manning_normal_depth_trapezoidal_open_channel() -> TestResult {
    let b = 1.5_f64;
    let z_l = 2.0_f64;
    let z_r = 1.5_f64;
    let max_depth = 2.5_f64;
    let n = 0.025_f64;
    let length = 120.0_f64;
    let slope = 0.0015_f64;
    let y_n = 0.9_f64;

    // Exact analytical Manning discharge for asymmetric trapezoidal channel.
    let area = (b + 0.5 * (z_l + z_r) * y_n) * y_n;
    let perimeter = b + y_n * ((1.0 + z_l * z_l).sqrt() + (1.0 + z_r * z_r).sqrt());
    let rh = area / perimeter;
    let q_exact = (1.0 / n) * area * rh.powf(2.0 / 3.0) * slope.sqrt();

    let z_out = 5.0;
    let z_in = z_out + slope * length;
    let spec = NativePipeNetworkSpec {
        vertical_datum: "LOCAL".to_string(),
        nodes: vec![
            PipeNodeSpec {
                id: "J_UP".to_string(),
                invert_m: z_in,
                initial_depth_m: y_n * 0.6,
                kind: PipeNodeKind::Junction {
                    max_depth_m: 3.0,
                    surcharge_depth_m: 0.0,
                    shaft_area_m2: 2.0,
                    ponding_area_m2: 0.0,
                },
            },
            PipeNodeSpec {
                id: "OUT".to_string(),
                invert_m: z_out,
                initial_depth_m: y_n,
                kind: PipeNodeKind::Outfall {
                    boundary: PipeOutfallBoundary::FixedStage(z_out + y_n),
                },
            },
        ],
        conduits: vec![PipeConduitSpec {
            id: "CH_TRAP".to_string(),
            from_node: "J_UP".to_string(),
            to_node: "OUT".to_string(),
            length_m: length,
            section: PipeCrossSection::Trapezoidal {
                bottom_width_m: b,
                left_slope: z_l,
                right_slope: z_r,
                max_depth_m: max_depth,
            },
            manning_n: n,
            in_offset_m: 0.0,
            out_offset_m: 0.0,
            initial_flow_m3_per_s: q_exact * 0.5,
        }],
        weirs: Vec::new(),
        orifices: Vec::new(),
        inflows: Vec::new(),
        config: NativePipeConfig {
            gravity: G,
            max_substep_s: 0.25,
            ..NativePipeConfig::default()
        },
    };

    let mut net = NativePipeNetwork::new(spec)?;
    let j_up = net.node_index("J_UP").ok_or("missing J_UP")?;
    let state = net.trial_to(500.0, &[(j_up, q_exact)], &[])?.accept();

    let y_sim = state.nodes[0].depth_m;
    let q_sim = state.conduits[0].flow_m3_per_s;
    let depth_err = (y_sim - y_n).abs() / y_n;
    let flow_err = (q_sim - q_exact).abs() / q_exact;

    assert!(
        depth_err < 0.005,
        "trapezoidal Manning depth error {:.4}% >= 0.5% (sim={y_sim:.6}, exact={y_n:.6})",
        depth_err * 100.0
    );
    assert!(
        flow_err < 0.005,
        "trapezoidal Manning flow error {:.4}% >= 0.5% (sim={q_sim:.6}, exact={q_exact:.6})",
        flow_err * 100.0
    );
    assert!(!state.nodes[0].surcharged);
    assert!(!state.conduits[0].pressurized);
    Ok(())
}

#[test]
fn broad_crested_weir_free_and_submerged_villemonte() -> TestResult {
    let cd = 1.70_f64;
    let crest_len = 2.5_f64;
    let crest_ht = 0.5_f64;
    let h1_target = 0.7_f64;
    let q_free_exact = cd * crest_len * h1_target.powf(1.5);

    let weir = WeirSpec {
        id: "W1".to_string(),
        from_node: "BASIN".to_string(),
        to_node: "OUT".to_string(),
        kind: WeirKind::Transverse,
        crest_height_m: crest_ht,
        crest_length_m: crest_len,
        opening_height_m: 1.5,
        discharge_coeff: cd,
        end_contractions: 0,
        flap_gate: false,
    };

    // 1. Free-flow steady-state simulation check.
    let spec_free = NativePipeNetworkSpec {
        vertical_datum: "LOCAL".to_string(),
        nodes: vec![
            PipeNodeSpec {
                id: "BASIN".to_string(),
                invert_m: 10.0,
                initial_depth_m: crest_ht + h1_target * 0.5,
                kind: PipeNodeKind::Storage {
                    max_depth_m: 3.0,
                    area_m2: 20.0,
                },
            },
            PipeNodeSpec {
                id: "OUT".to_string(),
                invert_m: 9.0,
                initial_depth_m: 0.0,
                kind: PipeNodeKind::Outfall {
                    boundary: PipeOutfallBoundary::Free,
                },
            },
        ],
        conduits: Vec::new(),
        weirs: vec![weir.clone()],
        orifices: Vec::new(),
        inflows: Vec::new(),
        config: NativePipeConfig {
            gravity: G,
            max_substep_s: 0.25,
            ..NativePipeConfig::default()
        },
    };
    let mut net_free = NativePipeNetwork::new(spec_free)?;
    let basin = net_free.node_index("BASIN").ok_or("missing BASIN")?;
    let st_free = net_free
        .trial_to(300.0, &[(basin, q_free_exact)], &[])?
        .accept();

    let h1_free_sim = st_free.weirs[0].head_over_crest_m;
    let q_free_sim = st_free.weirs[0].flow_m3_per_s;
    assert!(!st_free.weirs[0].submerged);
    assert!(
        (h1_free_sim - h1_target).abs() / h1_target < 0.005,
        "free weir head error >= 0.5% (sim={h1_free_sim:.6}, exact={h1_target:.6})"
    );
    assert!(
        (q_free_sim - q_free_exact).abs() / q_free_exact < 0.005,
        "free weir discharge error >= 0.5% (sim={q_free_sim:.6}, exact={q_free_exact:.6})"
    );

    // 2. Submerged weir with Villemonte factor (H2 / H1 = 0.6).
    let h2_target = 0.6 * h1_target;
    let villemonte = (1.0 - 0.6_f64.powf(1.5)).powf(0.385);
    let q_sub_exact = q_free_exact * villemonte;

    let direct_eval = evaluate_weir_flow(
        &weir,
        10.0,
        10.0 + crest_ht + h1_target,
        10.0 + crest_ht + h2_target,
        1.0,
    );
    assert!(direct_eval.submerged);
    assert!((direct_eval.submergence_factor - villemonte).abs() < 1e-12);
    assert!((direct_eval.flow_m3_per_s - q_sub_exact).abs() / q_sub_exact < 1e-12);

    let spec_sub = NativePipeNetworkSpec {
        vertical_datum: "LOCAL".to_string(),
        nodes: vec![
            PipeNodeSpec {
                id: "BASIN".to_string(),
                invert_m: 10.0,
                initial_depth_m: crest_ht + h1_target * 0.8,
                kind: PipeNodeKind::Storage {
                    max_depth_m: 3.0,
                    area_m2: 20.0,
                },
            },
            PipeNodeSpec {
                id: "OUT".to_string(),
                invert_m: 9.0,
                initial_depth_m: 1.0 + crest_ht + h2_target,
                kind: PipeNodeKind::Outfall {
                    boundary: PipeOutfallBoundary::FixedStage(10.0 + crest_ht + h2_target),
                },
            },
        ],
        conduits: Vec::new(),
        weirs: vec![weir],
        orifices: Vec::new(),
        inflows: Vec::new(),
        config: NativePipeConfig {
            gravity: G,
            max_substep_s: 0.25,
            ..NativePipeConfig::default()
        },
    };
    let mut net_sub = NativePipeNetwork::new(spec_sub)?;
    let basin_sub = net_sub.node_index("BASIN").ok_or("missing BASIN")?;
    let st_sub = net_sub
        .trial_to(400.0, &[(basin_sub, q_sub_exact)], &[])?
        .accept();

    let h1_sub_sim = st_sub.weirs[0].head_over_crest_m;
    let q_sub_sim = st_sub.weirs[0].flow_m3_per_s;
    assert!(st_sub.weirs[0].submerged);
    assert!(
        (h1_sub_sim - h1_target).abs() / h1_target < 0.005,
        "submerged weir head error >= 0.5% (sim={h1_sub_sim:.6}, exact={h1_target:.6})"
    );
    assert!(
        (q_sub_sim - q_sub_exact).abs() / q_sub_exact < 0.005,
        "submerged weir discharge error >= 0.5% (sim={q_sub_sim:.6}, exact={q_sub_exact:.6})"
    );
    Ok(())
}

#[test]
fn circular_and_rectangular_orifice_discharge_and_weir_transition() -> TestResult {
    // 1. Circular bottom orifice steady-state discharge.
    let diam = 0.4_f64;
    let area_circ = 0.25 * PI * diam * diam;
    let cd_circ = 0.62_f64;
    let dh_circ = 1.8_f64;
    let q_circ_exact = cd_circ * area_circ * (2.0 * G * dh_circ).sqrt();

    let spec_circ = NativePipeNetworkSpec {
        vertical_datum: "LOCAL".to_string(),
        nodes: vec![
            PipeNodeSpec {
                id: "TANK".to_string(),
                invert_m: 10.0,
                initial_depth_m: 1.0,
                kind: PipeNodeKind::Storage {
                    max_depth_m: 4.0,
                    area_m2: 15.0,
                },
            },
            PipeNodeSpec {
                id: "OUT".to_string(),
                invert_m: 9.0,
                initial_depth_m: 0.0,
                kind: PipeNodeKind::Outfall {
                    boundary: PipeOutfallBoundary::Free,
                },
            },
        ],
        conduits: Vec::new(),
        weirs: Vec::new(),
        orifices: vec![OrificeSpec {
            id: "O_CIRC".to_string(),
            from_node: "TANK".to_string(),
            to_node: "OUT".to_string(),
            kind: OrificeKind::Bottom,
            shape: OrificeShape::Circular { diameter_m: diam },
            offset_m: 0.0,
            discharge_coeff: cd_circ,
            flap_gate: false,
        }],
        inflows: Vec::new(),
        config: NativePipeConfig {
            gravity: G,
            max_substep_s: 0.25,
            ..NativePipeConfig::default()
        },
    };
    let mut net_circ = NativePipeNetwork::new(spec_circ)?;
    let tank = net_circ.node_index("TANK").ok_or("missing TANK")?;
    let st_circ = net_circ
        .trial_to(900.0, &[(tank, q_circ_exact)], &[])?
        .accept();

    let dh_sim = st_circ.orifices[0].effective_head_m;
    let q_sim = st_circ.orifices[0].flow_m3_per_s;
    assert!(!st_circ.orifices[0].weir_flow);
    assert!(
        (dh_sim - dh_circ).abs() / dh_circ < 0.005,
        "circular orifice head error >= 0.5% (sim={dh_sim:.6}, exact={dh_circ:.6})"
    );
    assert!(
        (q_sim - q_circ_exact).abs() / q_circ_exact < 0.005,
        "circular orifice discharge error >= 0.5% (sim={q_sim:.6}, exact={q_circ_exact:.6})"
    );

    // 2. Rectangular submerged side orifice steady-state discharge.
    let width = 0.5_f64;
    let height = 0.4_f64;
    let area_rect = width * height;
    let cd_rect = 0.60_f64;
    let offset = 0.2_f64;
    let h_up_target = 12.0_f64; // 2.0 m above invert (well above crown 10.6 m)
    let h_down_fixed = 10.8_f64; // 0.8 m above invert (above centroid 10.4 m)
    let dh_rect = h_up_target - h_down_fixed;
    let q_rect_exact = cd_rect * area_rect * (2.0 * G * dh_rect).sqrt();

    let rect_orifice = OrificeSpec {
        id: "O_RECT".to_string(),
        from_node: "TANK".to_string(),
        to_node: "OUT".to_string(),
        kind: OrificeKind::Side,
        shape: OrificeShape::Rectangular {
            width_m: width,
            height_m: height,
        },
        offset_m: offset,
        discharge_coeff: cd_rect,
        flap_gate: false,
    };

    let spec_rect = NativePipeNetworkSpec {
        vertical_datum: "LOCAL".to_string(),
        nodes: vec![
            PipeNodeSpec {
                id: "TANK".to_string(),
                invert_m: 10.0,
                initial_depth_m: 1.5,
                kind: PipeNodeKind::Storage {
                    max_depth_m: 4.0,
                    area_m2: 15.0,
                },
            },
            PipeNodeSpec {
                id: "OUT".to_string(),
                invert_m: 9.0,
                initial_depth_m: h_down_fixed - 9.0,
                kind: PipeNodeKind::Outfall {
                    boundary: PipeOutfallBoundary::FixedStage(h_down_fixed),
                },
            },
        ],
        conduits: Vec::new(),
        weirs: Vec::new(),
        orifices: vec![rect_orifice.clone()],
        inflows: Vec::new(),
        config: NativePipeConfig {
            gravity: G,
            max_substep_s: 0.25,
            ..NativePipeConfig::default()
        },
    };
    let mut net_rect = NativePipeNetwork::new(spec_rect)?;
    let tank_r = net_rect.node_index("TANK").ok_or("missing TANK")?;
    let st_rect = net_rect
        .trial_to(450.0, &[(tank_r, q_rect_exact)], &[])?
        .accept();

    let dh_r_sim = st_rect.orifices[0].effective_head_m;
    let q_r_sim = st_rect.orifices[0].flow_m3_per_s;
    assert!(!st_rect.orifices[0].weir_flow);
    assert!(
        (dh_r_sim - dh_rect).abs() / dh_rect < 0.005,
        "rectangular orifice head error >= 0.5% (sim={dh_r_sim:.6}, exact={dh_rect:.6})"
    );
    assert!(
        (q_r_sim - q_rect_exact).abs() / q_rect_exact < 0.005,
        "rectangular orifice discharge error >= 0.5% (sim={q_r_sim:.6}, exact={q_rect_exact:.6})"
    );

    // 3. Smooth C^0 weir-flow transition when side orifice is partially submerged.
    let z_crest = 10.0 + offset;
    let below = evaluate_orifice_flow(&rect_orifice, 10.0, z_crest + height - 1e-6, 9.0, 1.0, G);
    let above = evaluate_orifice_flow(&rect_orifice, 10.0, z_crest + height + 1e-6, 9.0, 1.0, G);
    assert!(below.weir_flow);
    assert!(!above.weir_flow);
    let jump = (above.flow_m3_per_s - below.flow_m3_per_s).abs() / above.flow_m3_per_s;
    assert!(
        jump < 1e-4,
        "side orifice weir-to-orifice transition discontinuity {jump:.6} >= 1e-4"
    );
    Ok(())
}

#[test]
fn inflow_series_hydrograph_volume_and_continuity() -> TestResult {
    // Triangular storm hydrograph: 0 -> 0.5 m³/s at 60 s -> 0 at 120 s (exact volume = 30.0 m³).
    let series = InflowSeries {
        id: "STORM1".to_string(),
        points: vec![(0.0, 0.0), (60.0, 0.5), (120.0, 0.0)],
    };
    let spec = NativePipeNetworkSpec {
        vertical_datum: "LOCAL".to_string(),
        nodes: vec![
            PipeNodeSpec {
                id: "J1".to_string(),
                invert_m: 10.0,
                initial_depth_m: 0.0,
                kind: PipeNodeKind::Junction {
                    max_depth_m: 3.0,
                    surcharge_depth_m: 2.0,
                    shaft_area_m2: 2.0,
                    ponding_area_m2: 0.0,
                },
            },
            PipeNodeSpec {
                id: "OUT".to_string(),
                invert_m: 9.5,
                initial_depth_m: 0.0,
                kind: PipeNodeKind::Outfall {
                    boundary: PipeOutfallBoundary::Free,
                },
            },
        ],
        conduits: vec![PipeConduitSpec {
            id: "C1".to_string(),
            from_node: "J1".to_string(),
            to_node: "OUT".to_string(),
            length_m: 50.0,
            section: PipeCrossSection::Circular { diameter_m: 0.8 },
            manning_n: 0.013,
            in_offset_m: 0.0,
            out_offset_m: 0.0,
            initial_flow_m3_per_s: 0.0,
        }],
        weirs: Vec::new(),
        orifices: Vec::new(),
        inflows: vec![NodeInflowSpec {
            baseline_pattern: None,
            node_id: "J1".to_string(),
            baseline_m3_per_s: 0.0,
            scale_factor: 1.0,
            series: Some(series),
        }],
        config: NativePipeConfig {
            gravity: G,
            max_substep_s: 0.25,
            ..NativePipeConfig::default()
        },
    };

    let mut net = NativePipeNetwork::new(spec)?;
    let state = net.run_to(180.0)?;
    let vol_err = (state.ledger.lateral_inflow_m3 - 30.0).abs() / 30.0;
    let continuity_err = state.ledger.residual_m3.abs() / state.ledger.lateral_inflow_m3;
    assert!(
        vol_err < 0.005,
        "hydrograph inflow volume error {:.4}% >= 0.5% (sim={:.4}, exact=30.0)",
        vol_err * 100.0,
        state.ledger.lateral_inflow_m3
    );
    assert!(
        continuity_err < 0.005,
        "continuity error {:.4}% >= 0.5% (residual={:.6} m³)",
        continuity_err * 100.0,
        state.ledger.residual_m3
    );
    assert!(state.ledger.outfall_outflow_m3 > 20.0);
    Ok(())
}

#[test]
fn full_inp_mixed_network_mass_conservation() -> TestResult {
    let inp = r#"
[OPTIONS]
FLOW_UNITS           CMS
ROUTING_STEP         0.25
MIN_SURFAREA         2.0

[JUNCTIONS]
;Name  Elev  MaxDepth  InitDepth  SurDepth  Aponded
J1     12.0  3.0       0.0        0.0       0.0
J2     11.5  3.0       0.0        0.0       0.0
J3     11.0  3.0       0.0        0.0       0.0
J4     10.5  3.0       0.0        0.0       0.0

[OUTFALLS]
;Name  Elev  Type
OUT1   10.0  FREE
OUT2   10.0  FREE

[CONDUITS]
;Name  From  To    Length  Roughness  InOffset  OutOffset  InitFlow
CH1    J1    J2    60.0    0.020      0.0       0.0        0.0
CH2    J2    J3    60.0    0.015      0.0       0.0        0.0
P1     J3    J4    50.0    0.013      0.0       0.0        0.0

[XSECTIONS]
;Link  Shape        Geom1  Geom2  Geom3  Geom4
CH1    TRAPEZOIDAL  2.0    1.5    1.5    1.5
CH2    RECT_OPEN    2.0    1.5    0      0
P1     CIRCULAR     0.8    0      0      0
W1     RECT_OPEN    1.0    1.5    0      0
O1     CIRCULAR     0.4    0      0      0

[WEIRS]
;Name  From  To    Type        CrestHt  Qcoeff  Gated  EndCon
W1     J4    OUT1  TRANSVERSE  0.4      1.70    NO     0

[ORIFICES]
;Name  From  To    Type    Offset  Qcoeff  Gated
O1     J4    OUT2  BOTTOM  0.0     0.62    NO

[INFLOWS]
;Node  Constituent  TimeSeries  Type  Mfactor  Sfactor  Baseline
J1     FLOW         STORM_TS    FLOW  1.0      1.0      0.05

[TIMESERIES]
;Name      Time   Value
STORM_TS   00:00  0.0
STORM_TS   00:02  0.45
STORM_TS   00:04  0.10
STORM_TS   00:06  0.0
"#;

    let spec = parse_swmm_inp(inp)?;
    assert_eq!(spec.nodes.len(), 6);
    assert_eq!(spec.conduits.len(), 3);
    assert_eq!(spec.weirs.len(), 1);
    assert_eq!(spec.orifices.len(), 1);
    assert_eq!(spec.inflows.len(), 1);

    let mut model = NativeDrainageModel::from_inp_str(inp)?;
    let state = model.run_to(360.0)?;

    let total_in = state.ledger.lateral_inflow_m3;
    let continuity_err = state.ledger.residual_m3.abs() / total_in.max(1e-9);
    assert!(
        total_in > 50.0,
        "expected > 50 m³ total inflow, got {total_in}"
    );
    assert!(
        continuity_err < 0.005,
        "full .inp continuity error {:.4}% >= 0.5% (residual={:.6} m³, inflow={:.4} m³)",
        continuity_err * 100.0,
        state.ledger.residual_m3,
        total_in
    );
    assert!(state.ledger.outfall_outflow_m3 > 30.0);
    assert!(state.orifices[0].flow_m3_per_s > 0.0);
    Ok(())
}

#[test]
fn inp_lps_pressurized_surcharge_hgl_and_continuity() -> TestResult {
    // High inflow (1200 LPS = 1.2 m³/s) into 0.5 m diameter pipes -> pressurized surcharge HGL.
    let inp = r#"
[OPTIONS]
FLOW_UNITS           LPS
ROUTING_STEP         0.20
MIN_SURFAREA         2.0

[JUNCTIONS]
J1     10.0  1.5  0.0  4.0  0.0
J2     9.5   1.5  0.0  4.0  0.0

[OUTFALLS]
OUT1   9.0   FIXED  9.8

[CONDUITS]
C1     J1    J2    40.0  0.013  0.0  0.0  0.0
C2     J2    OUT1  40.0  0.013  0.0  0.0  0.0

[XSECTIONS]
C1     CIRCULAR  0.5  0  0  0
C2     CIRCULAR  0.5  0  0  0

[INFLOWS]
J1     FLOW  SURGE_TS  FLOW  1.0  1.0  0.0

[TIMESERIES]
SURGE_TS  0.0     1200.0
SURGE_TS  0.05    1200.0
"#;

    let mut model = NativeDrainageModel::from_inp_str(inp)?;
    let state = model.run_to(120.0)?;

    let j1 = &state.nodes[0];
    let j2 = &state.nodes[1];
    let out = &state.nodes[2];

    // Both conduits must be pressurized and J1 must be surcharged with monotonic HGL.
    assert!(
        j1.surcharged && state.conduits[0].pressurized,
        "expected pressurized surcharge at J1/C1: J1 depth={:.3} m, C1 depth={:.3} m",
        j1.depth_m,
        state.conduits[0].depth_m
    );
    assert!(
        j1.head_m > j2.head_m && j2.head_m > out.head_m,
        "expected monotonic HGL: J1={:.3}, J2={:.3}, OUT={:.3}",
        j1.head_m,
        j2.head_m,
        out.head_m
    );
    assert!(j1.head_m > j1.invert_m + 0.5);

    let continuity_err = state.ledger.residual_m3.abs() / state.ledger.lateral_inflow_m3;
    assert!(
        continuity_err < 0.005,
        "pressurized surcharge continuity error {:.4}% >= 0.5% (residual={:.6} m³)",
        continuity_err * 100.0,
        state.ledger.residual_m3
    );
    Ok(())
}

#[test]
fn inp_parser_rejects_invalid_inputs() {
    assert!(parse_swmm_inp("").is_err());
    assert!(parse_swmm_inp("[OPTIONS]\nFLOW_UNITS CFS\n[OUTFALLS]\nOUT 0.0 FREE\n").is_err());
    assert!(
        parse_swmm_inp(
            "[JUNCTIONS]\nJ1 10.0 2.0\n[OUTFALLS]\nOUT 9.0 FREE\n[CONDUITS]\nC1 J1 OUT 50.0 0.013\n"
        )
        .is_err()
    );
    assert!(parse_swmm_inp("[JUNCTIONS]\nJ1 10.0 2.0\n[INFLOWS]\nJ1 FLOW MISSING_TS\n").is_err());
}

#[test]
fn structure_control_settings_and_snapshot_restart() -> TestResult {
    let inp = r#"
[OPTIONS]
FLOW_UNITS           CMS
ROUTING_STEP         0.25

[JUNCTIONS]
J1     10.0  3.0  1.5  0.0  0.0

[OUTFALLS]
OUT1   9.0   FREE
OUT2   9.0   FREE

[XSECTIONS]
W1     RECT_OPEN  1.0  2.0  0  0
O1     CIRCULAR   0.4  0    0  0

[WEIRS]
W1     J1  OUT1  TRANSVERSE  0.5  1.70  NO  0

[ORIFICES]
O1     J1  OUT2  BOTTOM  0.0  0.62  NO
"#;

    let mut model = NativeDrainageModel::from_inp_str(inp)?;
    let j1 = model.node_index("J1").ok_or("missing J1")?;
    let w1 = model.weir_index("W1").ok_or("missing W1")?;
    let o1 = model.orifice_index("O1").ok_or("missing O1")?;

    // Run with both open.
    let s1 = model.trial_to(20.0, &[(j1, 0.8)], &[])?.accept();
    assert!(s1.weirs[0].flow_m3_per_s > 0.0);
    assert!(s1.orifices[0].flow_m3_per_s > 0.0);

    // Close weir and half-close orifice.
    let s2 = model
        .trial_to_with_structures(40.0, &[(j1, 0.8)], &[], &[(w1, 0.0)], &[(o1, 0.5)])?
        .accept();
    assert_eq!(s2.weirs[0].flow_m3_per_s, 0.0);
    assert_eq!(s2.weirs[0].setting, 0.0);
    assert_eq!(s2.orifices[0].setting, 0.5);
    assert!(s2.orifices[0].flow_m3_per_s > 0.0);

    // Snapshot & bit-identical replay.
    let snap = model.snapshot_data();
    let expected = model
        .trial_to_with_structures(60.0, &[(j1, 0.5)], &[], &[(w1, 1.0)], &[(o1, 1.0)])?
        .accept();
    model.import_snapshot(&snap)?;
    let replayed = model
        .trial_to_with_structures(60.0, &[(j1, 0.5)], &[], &[(w1, 1.0)], &[(o1, 1.0)])?
        .accept();
    assert_eq!(replayed, expected);
    Ok(())
}
