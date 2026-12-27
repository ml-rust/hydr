//! Ponding volume balance, partly closed conduits, and `.inp` entries that change the hydraulics.

use hydr_drainage::drainage::{
    DrainageError, NativePipeNetwork, NativePipeNetworkSpec, PipeNodeKind, parse_swmm_inp,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const NODES: &str = "[OPTIONS]\nFLOW_UNITS CMS\n[JUNCTIONS]\nJ1 10 2 1\n[OUTFALLS]\nO1 8 FREE\n";
const PIPE: &str = "[CONDUITS]\nC1 J1 O1 100 0.013\n[XSECTIONS]\nC1 CIRCULAR 0.5\n";

fn parse(extra: &str) -> Result<NativePipeNetworkSpec, DrainageError> {
    parse_swmm_inp(&format!("{NODES}{PIPE}{extra}"))
}

fn refused(src: &str, word: &str) {
    let message = parse_swmm_inp(src).err().map(|e| e.to_string());
    let named = message.as_ref().is_some_and(|m| m.contains(word));
    assert!(named, "expected an error about `{word}`, got {message:?}");
}

#[test]
fn ponding_neither_creates_nor_loses_water() -> TestResult {
    let mut net = NativePipeNetwork::from_inp_str("[JUNCTIONS]\nJ1 0 2 0 0 100\n")?;
    // Fill past the rim, then drain back below it.
    for (until, rate) in [(60.0, 1.0), (118.0, -1.0)] {
        let state = net.trial_to(until, &[(0, rate)], &[])?.accept();
        let l = state.ledger;
        assert!(l.residual_m3.abs() < 1e-6, "at {until} s: {l:?}");
    }
    // 2 m3 are left in the shaft.
    let depth = net.state().nodes[0].depth_m;
    assert!((depth - 2.0 / 1.167).abs() < 1e-6, "{depth}");
    Ok(())
}

#[test]
fn a_partly_closed_conduit_does_not_depend_on_the_step_length() -> TestResult {
    let flow = |setting: f64, step_s: f64| -> Result<f64, DrainageError> {
        let mut spec = parse("")?;
        spec.config.max_substep_s = step_s;
        spec.nodes[0].kind = PipeNodeKind::Storage {
            max_depth_m: 3.0,
            area_m2: 1e6,
        };
        let mut net = NativePipeNetwork::new(spec)?;
        let state = net.trial_to(600.0, &[], &[(0, setting)])?.accept();
        Ok(state.conduits[0].flow_m3_per_s)
    };
    let open = flow(1.0, 0.5)?;
    assert!(open > 0.1, "{open}");
    for step_s in [0.5, 0.05] {
        let half = flow(0.5, step_s)?;
        assert!(
            (half / open - 0.5).abs() < 0.01,
            "step {step_s}: {half} of {open}"
        );
    }
    Ok(())
}

#[test]
fn elevation_offsets_are_measured_from_the_node_invert() -> TestResult {
    let src = format!(
        "{}[CONDUITS]\nC1 J1 O1 100 0.013 10.5 *\n[XSECTIONS]\nC1 CIRCULAR 0.5\nW1 RECT_OPEN 1 2\nR1 CIRCULAR 0.3\n\
         [WEIRS]\nW1 J1 O1 TRANSVERSE 11.5 1.8\n[ORIFICES]\nR1 J1 O1 SIDE 10.25 0.6\n",
        NODES.replace("CMS\n", "CMS\nLINK_OFFSETS ELEVATION\n")
    );
    let spec = parse_swmm_inp(&src)?;
    assert_eq!(spec.conduits[0].in_offset_m, 0.5);
    assert_eq!(spec.conduits[0].out_offset_m, 0.0);
    assert_eq!(spec.weirs[0].crest_height_m, 1.5);
    assert_eq!(spec.orifices[0].offset_m, 0.25);
    Ok(())
}

#[test]
fn options_apply_wherever_they_appear() -> TestResult {
    let spec = parse("[OPTIONS]\nMIN_SURFAREA 4\n")?;
    assert!(matches!(
        spec.nodes[0].kind,
        PipeNodeKind::Junction {
            shaft_area_m2: 4.0,
            ..
        }
    ));
    Ok(())
}

#[test]
fn dated_series_run_over_midnight() -> TestResult {
    let inflow = "[INFLOWS]\nJ1 FLOW T1\n[TIMESERIES]\nT1 01/31/2024 23:00 1\nT1 23:30 2\nT1 02/01/2024 1:00 3\n";
    let times = |extra: &str| -> Result<Vec<f64>, Box<dyn std::error::Error>> {
        let spec = parse(&format!("{extra}{inflow}"))?;
        let series = spec.inflows[0].series.clone().ok_or("no series")?;
        Ok(series.points.iter().map(|p| p.0 / 3600.0).collect())
    };
    // Without a start date, times count from midnight of the first date.
    assert_eq!(times("")?, [23.0, 23.5, 25.0]);
    let start = "[OPTIONS]\nSTART_DATE JAN-31-2024\nSTART_TIME 22:00:00\n";
    assert_eq!(times(start)?, [1.0, 1.5, 3.0]);
    Ok(())
}

#[test]
fn links_and_shapes_that_cannot_be_modelled_are_refused() -> TestResult {
    let net = format!("{NODES}{PIPE}");
    refused(&format!("{net}[PUMPS]\nP1 J1 O1 *\n"), "PUMPS");
    refused(
        &format!("{net}[OUTLETS]\nL1 J1 O1 0 FUNCTIONAL/DEPTH 1 0.5\n"),
        "OUTLETS",
    );
    refused(
        &net.replace("CIRCULAR 0.5", "CIRCULAR 0.5 0 0 0 2"),
        "barrels",
    );
    refused(
        &format!("{net}[STORAGE]\nS1 9 3 0 FUNCTIONAL 100 1 50\n"),
        "exponent",
    );
    // An empty section and a single barrel stay valid.
    parse_swmm_inp(&format!(
        "{}[PUMPS]\n;;none\n",
        net.replace("0.5", "0.5 0 0 0 1")
    ))?;
    Ok(())
}
