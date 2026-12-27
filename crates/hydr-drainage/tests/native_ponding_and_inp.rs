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
    let mut net = NativePipeNetwork::from_inp_str(
        "[OPTIONS]\nALLOW_PONDING YES\n[JUNCTIONS]\nJ1 0 2 0 0 100\n",
    )?;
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

#[test]
fn junctions_pond_only_when_the_options_allow_it() -> TestResult {
    for (option, expected) in [
        ("", 0.0),
        ("ALLOW_PONDING NO", 0.0),
        ("ALLOW_PONDING YES", 100.0),
    ] {
        let spec = parse_swmm_inp(&format!(
            "[JUNCTIONS]\nJ1 0 2 0 0 100\n[OPTIONS]\n{option}\n"
        ))?;
        let ponding = match spec.nodes[0].kind {
            PipeNodeKind::Junction {
                ponding_area_m2, ..
            } => ponding_area_m2,
            _ => f64::NAN,
        };
        assert_eq!(ponding, expected, "`{option}`");
    }
    Ok(())
}

#[test]
fn a_full_storage_node_floods() -> TestResult {
    // 10 m2 and 3 m deep, so 60 m3 of inflow fills it and spills 30 m3.
    let mut net = NativePipeNetwork::from_inp_str("[STORAGE]\nS1 0 3 0 FUNCTIONAL 0 0 10\n")?;
    let state = net.trial_to(60.0, &[(0, 1.0)], &[])?.accept();
    assert_eq!(state.nodes[0].depth_m, 3.0);
    assert!((state.nodes[0].flooding_m3_per_s - 1.0).abs() < 1e-9);
    let l = state.ledger;
    assert!((l.flooding_loss_m3 - 30.0).abs() < 1e-9, "{l:?}");
    assert!(l.residual_m3.abs() < 1e-9, "{l:?}");
    Ok(())
}

#[test]
fn storage_losses_that_cannot_be_modelled_are_refused() -> TestResult {
    let net = |extra: &str| format!("[STORAGE]\nS1 0 3 0 FUNCTIONAL 0 0 10 {extra}\n");
    refused(&net("1.5"), "surcharge");
    refused(&net("0 0 90 5 0.2"), "seepage");
    parse_swmm_inp(&net("0 1 0 0 0"))?;
    Ok(())
}

/// Inflow to `J1` at each hour after the start on Friday 2024-05-31 at 22:00.
fn inflow_at(extra: &str, hours: &[f64]) -> Result<Vec<f64>, DrainageError> {
    let start = "[OPTIONS]\nSTART_DATE 05/31/2024\nSTART_TIME 22:00\n";
    let spec = parse(&format!("{start}{extra}"))?;
    let total = |h: &f64| spec.inflows.iter().map(|i| i.flow_at(h * 3600.0)).sum();
    Ok(hours.iter().map(total).collect())
}

const PATTERNS: &str = "[PATTERNS]\nM MONTHLY 1 1 1 1 5 6\nM 1 1 1 1 1 1\nD DAILY 1 1 1 1 1 2 3\n\
     H HOURLY 1 1 1 1 1 1 1 1 1 1 1 1\nH 1 1 1 1 1 1 1 1 1 1 1 10\n\
     W WEEKEND 7 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1\n";

#[test]
fn dry_weather_flow_follows_its_patterns() -> TestResult {
    // The last entry of a node counts, and other constituents are left out.
    let plain =
        "[DWF]\nJ1 FLOW 9\nJ1 FLOW 0.5\nJ1 TSS 100\n[INFLOWS]\nJ1 FLOW \"\" FLOW 1 1 0.25\n";
    assert_eq!(inflow_at(plain, &[0.5])?, [0.75]);
    // Friday 22:30 and 23:30 in May, then Saturday 00:30 and Monday 23:30 in June.
    let hours = [0.5, 1.5, 2.5, 73.5];
    let all = format!("{PATTERNS}[DWF]\nJ1 FLOW 1 \"H\" \"\" M W D\n");
    assert_eq!(
        inflow_at(&all.replace(" \"\"", ""), &hours)?,
        [10.0, 100.0, 126.0, 60.0]
    );
    let monthly = format!("{PATTERNS}[DWF]\nJ1 FLOW 1 \"\" \"M\"\n");
    assert_eq!(inflow_at(&monthly, &hours)?, [5.0, 5.0, 6.0, 6.0]);
    let weekend = format!("{PATTERNS}[DWF]\nJ1 FLOW 1 W\n");
    assert_eq!(inflow_at(&weekend, &hours)?, [1.0, 1.0, 7.0, 1.0]);
    refused(
        &format!("{NODES}{PIPE}[DWF]\nJ1 FLOW 1 NONE_SUCH\n"),
        "NONE_SUCH",
    );
    Ok(())
}

#[test]
fn a_baseline_pattern_leaves_the_series_alone() -> TestResult {
    let src =
        format!("{PATTERNS}[INFLOWS]\nJ1 FLOW T1 FLOW 1 2 0.5 H\n[TIMESERIES]\nT1 0 3\nT1 9 3\n");
    assert_eq!(inflow_at(&src, &[0.5, 1.5])?, [6.5, 11.0]);
    Ok(())
}
