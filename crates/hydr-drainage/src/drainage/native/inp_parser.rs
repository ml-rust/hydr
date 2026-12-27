//! Pure-Rust SWMM `.inp` network parser for `NativePipeNetwork`.
//!
//! Parses `[OPTIONS]`, `[JUNCTIONS]`, `[STORAGE]`, `[OUTFALLS]`, `[CONDUITS]`, `[XSECTIONS]`,
//! `[WEIRS]`, `[ORIFICES]`, `[INFLOWS]`, and `[TIMESERIES]` in SI units (`CMS` or `LPS`)
//! directly into a runnable [`NativePipeNetworkSpec`] with zero external binary dependencies.

use super::super::DrainageError;
use super::geometry::PipeCrossSection;
use super::network::{
    NativePipeConfig, NativePipeNetworkSpec, PipeConduitSpec, PipeNodeKind, PipeNodeSpec,
    PipeOutfallBoundary,
};
use super::structures::{
    InflowSeries, NodeInflowSpec, OrificeKind, OrificeShape, OrificeSpec, WeirKind, WeirSpec,
};
use std::collections::BTreeMap;

/// Default minimum manhole plan surface area (`m²`, matching 12.566 ft²).
const DEFAULT_MIN_SURFAREA_M2: f64 = 1.167;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section {
    None,
    Options,
    Junctions,
    Storage,
    Outfalls,
    Conduits,
    XSections,
    Weirs,
    Orifices,
    Inflows,
    TimeSeries,
    Unsupported,
    Ignored,
}

#[derive(Clone, Debug)]
struct RawConduit {
    id: String,
    from_node: String,
    to_node: String,
    length_m: f64,
    manning_n: f64,
    in_offset: Option<f64>,
    out_offset: Option<f64>,
    initial_flow_raw: f64,
}

#[derive(Clone, Debug)]
struct RawXSection {
    shape: String,
    geom1: f64,
    geom2: f64,
    geom3: f64,
    geom4: f64,
}

#[derive(Clone, Debug)]
struct RawWeir {
    id: String,
    from_node: String,
    to_node: String,
    kind: WeirKind,
    crest: Option<f64>,
    discharge_coeff: f64,
    flap_gate: bool,
    end_contractions: u32,
}

#[derive(Clone, Debug)]
struct RawOrifice {
    id: String,
    from_node: String,
    to_node: String,
    kind: OrificeKind,
    offset: Option<f64>,
    discharge_coeff: f64,
    flap_gate: bool,
}

/// `[OPTIONS]` values. Sections come in any order, so they are applied at the end.
#[derive(Clone, Debug)]
struct Options {
    flow_scale_m3_per_s: f64,
    min_surfarea_m2: f64,
    offsets_are_elevations: bool,
    start_day: Option<i64>,
    start_time_s: f64,
    config: NativePipeConfig,
}

/// A time series entry. `day` is the calendar day of a dated entry, and the time
/// of an entry without one counts from the start of the simulation.
#[derive(Clone, Copy, Debug)]
struct RawPoint {
    day: Option<i64>,
    time_s: f64,
    value: f64,
}

#[derive(Clone, Debug)]
struct RawInflow {
    node_id: String,
    series_name: Option<String>,
    scale_factor: f64,
    baseline_raw: f64,
}

/// Parses an SI-unit (`CMS` or `LPS`) `.inp` drainage network string into a [`NativePipeNetworkSpec`].
///
/// Supports `[OPTIONS]`, `[JUNCTIONS]`, `[STORAGE]`, `[OUTFALLS]`, `[CONDUITS]`,
/// `[XSECTIONS]` (`CIRCULAR`, `RECT_CLOSED`, `RECT_OPEN`, `TRAPEZOIDAL`), `[WEIRS]`,
/// `[ORIFICES]`, `[INFLOWS]`, and `[TIMESERIES]`.
pub fn parse_swmm_inp(src: &str) -> Result<NativePipeNetworkSpec, DrainageError> {
    if src.trim().is_empty() {
        return Err(DrainageError::input(".inp source must not be empty"));
    }

    let mut section = Section::None;
    let mut options = Options {
        flow_scale_m3_per_s: 1.0,
        min_surfarea_m2: DEFAULT_MIN_SURFAREA_M2,
        offsets_are_elevations: false,
        start_day: None,
        start_time_s: 0.0,
        config: NativePipeConfig::default(),
    };

    let mut nodes: Vec<PipeNodeSpec> = Vec::new();
    let mut raw_conduits: Vec<RawConduit> = Vec::new();
    let mut raw_xsections: BTreeMap<String, RawXSection> = BTreeMap::new();
    let mut raw_weirs: Vec<RawWeir> = Vec::new();
    let mut raw_orifices: Vec<RawOrifice> = Vec::new();
    let mut raw_inflows: Vec<RawInflow> = Vec::new();
    let mut raw_timeseries: BTreeMap<String, Vec<RawPoint>> = BTreeMap::new();

    for (line_idx, raw_line) in src.lines().enumerate() {
        let line_no = line_idx + 1;
        let stripped = strip_comment(raw_line).trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with('[') && stripped.ends_with(']') {
            let name = stripped[1..stripped.len() - 1].trim().to_ascii_uppercase();
            section = match name.as_str() {
                "OPTIONS" => Section::Options,
                "JUNCTIONS" => Section::Junctions,
                "STORAGE" => Section::Storage,
                "OUTFALLS" => Section::Outfalls,
                "CONDUITS" => Section::Conduits,
                "XSECTIONS" => Section::XSections,
                "WEIRS" => Section::Weirs,
                "ORIFICES" => Section::Orifices,
                "INFLOWS" => Section::Inflows,
                "TIMESERIES" => Section::TimeSeries,
                "PUMPS" | "OUTLETS" => Section::Unsupported,
                _ => Section::Ignored,
            };
            continue;
        }

        let tokens: Vec<&str> = stripped.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }

        match section {
            Section::None | Section::Ignored => {}
            Section::Unsupported => {
                return Err(DrainageError::input(format!(
                    "line {line_no}: link `{}` is in [PUMPS] or [OUTLETS], which are not supported",
                    tokens[0]
                )));
            }
            Section::Options => {
                parse_option_line(&tokens, line_no, &mut options)?;
            }
            Section::Junctions => {
                nodes.push(parse_junction_line(&tokens, line_no)?);
            }
            Section::Storage => {
                nodes.push(parse_storage_line(&tokens, line_no)?);
            }
            Section::Outfalls => {
                nodes.push(parse_outfall_line(&tokens, line_no)?);
            }
            Section::Conduits => {
                raw_conduits.push(parse_conduit_line(&tokens, line_no)?);
            }
            Section::XSections => {
                let (link_id, xsec) = parse_xsection_line(&tokens, line_no)?;
                raw_xsections.insert(link_id, xsec);
            }
            Section::Weirs => {
                raw_weirs.push(parse_weir_line(&tokens, line_no)?);
            }
            Section::Orifices => {
                raw_orifices.push(parse_orifice_line(&tokens, line_no)?);
            }
            Section::Inflows => {
                if let Some(inflow) = parse_inflow_line(&tokens, line_no)? {
                    raw_inflows.push(inflow);
                }
            }
            Section::TimeSeries => {
                parse_timeseries_line(&tokens, line_no, &mut raw_timeseries)?;
            }
        }
    }

    let Options {
        flow_scale_m3_per_s,
        config,
        ..
    } = options;
    for node in &mut nodes {
        if let PipeNodeKind::Junction { shaft_area_m2, .. } = &mut node.kind {
            *shaft_area_m2 = options.min_surfarea_m2;
        }
    }
    let inverts: BTreeMap<String, f64> = nodes.iter().map(|n| (n.id.clone(), n.invert_m)).collect();
    // `*` puts a link at the node's invert, and so does an elevation below it.
    let depth_offset = |offset: Option<f64>, node: &str| match (offset, inverts.get(node)) {
        (Some(z), Some(invert)) if options.offsets_are_elevations => (z - invert).max(0.0),
        (offset, _) => offset.unwrap_or(0.0),
    };

    // Build conduits with resolved [XSECTIONS].
    let mut conduits = Vec::with_capacity(raw_conduits.len());
    for rc in raw_conduits {
        let Some(xsec) = raw_xsections.get(&rc.id) else {
            return Err(DrainageError::input(format!(
                "conduit `{}` has no matching entry in [XSECTIONS]",
                rc.id
            )));
        };
        let section = build_conduit_section(&rc.id, xsec)?;
        conduits.push(PipeConduitSpec {
            in_offset_m: depth_offset(rc.in_offset, &rc.from_node),
            out_offset_m: depth_offset(rc.out_offset, &rc.to_node),
            id: rc.id,
            from_node: rc.from_node,
            to_node: rc.to_node,
            length_m: rc.length_m,
            section,
            manning_n: rc.manning_n,
            initial_flow_m3_per_s: rc.initial_flow_raw * flow_scale_m3_per_s,
        });
    }

    // Resolve junctions whose MaxDepth was omitted or 0 in [JUNCTIONS].
    resolve_zero_max_depths(&mut nodes, &conduits);

    // Build weirs with resolved [XSECTIONS].
    let mut weirs = Vec::with_capacity(raw_weirs.len());
    for rw in raw_weirs {
        let Some(xsec) = raw_xsections.get(&rw.id) else {
            return Err(DrainageError::input(format!(
                "weir `{}` has no matching entry in [XSECTIONS]",
                rw.id
            )));
        };
        let (opening_height_m, crest_length_m) = match xsec.shape.as_str() {
            "RECT_OPEN" => (xsec.geom1, xsec.geom2),
            other => {
                return Err(DrainageError::input(format!(
                    "weir `{}` requires RECT_OPEN in [XSECTIONS], got `{other}`",
                    rw.id
                )));
            }
        };
        weirs.push(WeirSpec {
            crest_height_m: depth_offset(rw.crest, &rw.from_node),
            id: rw.id,
            from_node: rw.from_node,
            to_node: rw.to_node,
            kind: rw.kind,
            crest_length_m,
            opening_height_m,
            discharge_coeff: rw.discharge_coeff,
            end_contractions: rw.end_contractions,
            flap_gate: rw.flap_gate,
        });
    }

    // Build orifices with resolved [XSECTIONS].
    let mut orifices = Vec::with_capacity(raw_orifices.len());
    for ro in raw_orifices {
        let Some(xsec) = raw_xsections.get(&ro.id) else {
            return Err(DrainageError::input(format!(
                "orifice `{}` has no matching entry in [XSECTIONS]",
                ro.id
            )));
        };
        let shape = match xsec.shape.as_str() {
            "CIRCULAR" => OrificeShape::Circular {
                diameter_m: xsec.geom1,
            },
            "RECT_CLOSED" => OrificeShape::Rectangular {
                width_m: xsec.geom2,
                height_m: xsec.geom1,
            },
            other => {
                return Err(DrainageError::input(format!(
                    "orifice `{}` requires CIRCULAR or RECT_CLOSED in [XSECTIONS], got `{other}`",
                    ro.id
                )));
            }
        };
        orifices.push(OrificeSpec {
            offset_m: depth_offset(ro.offset, &ro.from_node),
            id: ro.id,
            from_node: ro.from_node,
            to_node: ro.to_node,
            kind: ro.kind,
            shape,
            discharge_coeff: ro.discharge_coeff,
            flap_gate: ro.flap_gate,
        });
    }

    // Dated entries count from the start date, or from the earliest date without one.
    let first_day = raw_timeseries
        .values()
        .flatten()
        .filter_map(|p| p.day)
        .min();
    let start_day = options.start_day.or(first_day).unwrap_or(0);
    let elapsed_s = |p: &RawPoint| match p.day {
        Some(day) => (day - start_day) as f64 * 86_400.0 + p.time_s - options.start_time_s,
        None => p.time_s,
    };

    // Build node inflows with resolved [TIMESERIES] scaled to m³/s.
    let mut inflows = Vec::with_capacity(raw_inflows.len());
    for ri in raw_inflows {
        let series = match ri.series_name {
            Some(name) => {
                let Some(raw_pts) = raw_timeseries.get(&name) else {
                    return Err(DrainageError::input(format!(
                        "inflow on node `{}` references unknown timeseries `{name}`",
                        ri.node_id
                    )));
                };
                let scaled_pts = raw_pts
                    .iter()
                    .map(|p| (elapsed_s(p), p.value * flow_scale_m3_per_s))
                    .collect();
                Some(InflowSeries {
                    id: name,
                    points: scaled_pts,
                })
            }
            None => None,
        };
        inflows.push(NodeInflowSpec {
            node_id: ri.node_id,
            baseline_m3_per_s: ri.baseline_raw * flow_scale_m3_per_s,
            scale_factor: ri.scale_factor,
            series,
        });
    }

    let spec = NativePipeNetworkSpec {
        vertical_datum: "INP-LOCAL".to_string(),
        nodes,
        conduits,
        weirs,
        orifices,
        inflows,
        config,
    };
    spec.validate_topology()?;
    Ok(spec)
}

fn strip_comment(line: &str) -> &str {
    match line.find(';') {
        Some(idx) => &line[..idx],
        None => line,
    }
}

fn parse_f64(token: &str, field: &str, line_no: usize) -> Result<f64, DrainageError> {
    token.parse::<f64>().map_err(|_| {
        DrainageError::input(format!(
            "line {line_no}: invalid float `{token}` for {field}"
        ))
    })
}

fn parse_time_s(token: &str, line_no: usize) -> Result<f64, DrainageError> {
    if token.contains(':') {
        let parts: Vec<&str> = token.split(':').collect();
        if parts.len() < 2 || parts.len() > 3 {
            return Err(DrainageError::input(format!(
                "line {line_no}: invalid HH:MM[:SS] time `{token}`"
            )));
        }
        let h = parse_f64(parts[0], "hours", line_no)?;
        let m = parse_f64(parts[1], "minutes", line_no)?;
        let s = if parts.len() == 3 {
            parse_f64(parts[2], "seconds", line_no)?
        } else {
            0.0
        };
        Ok(h * 3600.0 + m * 60.0 + s)
    } else {
        let hours = parse_f64(token, "time_hours", line_no)?;
        Ok(hours * 3600.0)
    }
}

/// Reads a link offset. `*` and a missing column mean the node's invert.
fn parse_offset(
    token: Option<&&str>,
    field: &str,
    line_no: usize,
) -> Result<Option<f64>, DrainageError> {
    match token {
        None | Some(&"*") => Ok(None),
        Some(t) => parse_f64(t, field, line_no).map(Some),
    }
}

fn is_date(token: &str) -> bool {
    token.split(['/', '-']).filter(|p| !p.is_empty()).count() == 3
}

/// Reads `MM/DD/YYYY`, with `/` or `-` and an optional month name, as a day number.
fn parse_date(token: &str, line_no: usize) -> Result<i64, DrainageError> {
    const MONTHS: [&str; 12] = [
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    ];
    let parts: Vec<&str> = token.split(['/', '-']).collect();
    let date = if let [m, d, y] = parts[..] {
        let named = MONTHS.iter().position(|n| m.eq_ignore_ascii_case(n));
        let month = named.map(|i| i as i64 + 1).or_else(|| m.parse().ok());
        month.zip(d.parse::<i64>().ok()).zip(y.parse::<i64>().ok())
    } else {
        None
    };
    match date {
        Some(((m @ 1..=12, d @ 1..=31), y @ 0..=9999)) => {
            // Days in the proleptic Gregorian calendar, with the year starting in March.
            let y = if m <= 2 { y - 1 } else { y };
            let day_of_year = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
            Ok(365 * y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + day_of_year)
        }
        _ => Err(DrainageError::input(format!(
            "line {line_no}: invalid MM/DD/YYYY date `{token}`"
        ))),
    }
}

fn parse_bool_gate(token: Option<&&str>) -> bool {
    token.is_some_and(|t| t.eq_ignore_ascii_case("YES") || t.eq_ignore_ascii_case("TRUE"))
}

fn parse_option_line(
    tokens: &[&str],
    line_no: usize,
    options: &mut Options,
) -> Result<(), DrainageError> {
    if tokens.len() < 2 {
        return Ok(());
    }
    let key = tokens[0].to_ascii_uppercase();
    let val = tokens[1].to_ascii_uppercase();
    match key.as_str() {
        "FLOW_UNITS" => match val.as_str() {
            "CMS" => options.flow_scale_m3_per_s = 1.0,
            "LPS" => options.flow_scale_m3_per_s = 1e-3,
            other => {
                return Err(DrainageError::input(format!(
                    "line {line_no}: unsupported FLOW_UNITS `{other}`; pure-Rust parser requires SI units (`CMS` or `LPS`)"
                )));
            }
        },
        "ROUTING_STEP" => {
            let step_s = if tokens[1].contains(':') {
                parse_time_s(tokens[1], line_no)?
            } else {
                parse_f64(tokens[1], "ROUTING_STEP", line_no)?
            };
            if step_s.is_finite() && step_s > 0.0 {
                options.config.max_substep_s = step_s.min(options.config.max_substep_s);
            }
        }
        "LINK_OFFSETS" => options.offsets_are_elevations = val == "ELEVATION",
        "START_DATE" => options.start_day = Some(parse_date(tokens[1], line_no)?),
        "START_TIME" => options.start_time_s = parse_time_s(tokens[1], line_no)?,
        "MIN_SURFAREA" => {
            let area = parse_f64(tokens[1], "MIN_SURFAREA", line_no)?;
            if area.is_finite() && area > 0.0 {
                options.min_surfarea_m2 = area;
            }
        }
        _ => {}
    }
    Ok(())
}

fn parse_junction_line(tokens: &[&str], line_no: usize) -> Result<PipeNodeSpec, DrainageError> {
    if tokens.len() < 2 {
        return Err(DrainageError::input(format!(
            "line {line_no}: [JUNCTIONS] requires at least Name and Elevation"
        )));
    }
    let id = tokens[0].to_string();
    let invert_m = parse_f64(tokens[1], "junction Elevation", line_no)?;
    let max_depth_m = if tokens.len() >= 3 {
        parse_f64(tokens[2], "junction MaxDepth", line_no)?
    } else {
        0.0
    };
    let initial_depth_m = if tokens.len() >= 4 {
        parse_f64(tokens[3], "junction InitDepth", line_no)?
    } else {
        0.0
    };
    let surcharge_depth_m = if tokens.len() >= 5 {
        parse_f64(tokens[4], "junction SurDepth", line_no)?
    } else {
        0.0
    };
    let ponding_area_m2 = if tokens.len() >= 6 {
        parse_f64(tokens[5], "junction Aponded", line_no)?
    } else {
        0.0
    };
    Ok(PipeNodeSpec {
        id,
        invert_m,
        initial_depth_m,
        kind: PipeNodeKind::Junction {
            max_depth_m,
            surcharge_depth_m,
            shaft_area_m2: DEFAULT_MIN_SURFAREA_M2,
            ponding_area_m2,
        },
    })
}

fn parse_storage_line(tokens: &[&str], line_no: usize) -> Result<PipeNodeSpec, DrainageError> {
    if tokens.len() < 8 {
        return Err(DrainageError::input(format!(
            "line {line_no}: [STORAGE] requires Name Elev MaxDepth InitDepth FUNCTIONAL A B C"
        )));
    }
    let id = tokens[0].to_string();
    let invert_m = parse_f64(tokens[1], "storage Elev", line_no)?;
    let max_depth_m = parse_f64(tokens[2], "storage MaxDepth", line_no)?;
    let initial_depth_m = parse_f64(tokens[3], "storage InitDepth", line_no)?;
    if !tokens[4].eq_ignore_ascii_case("FUNCTIONAL") {
        return Err(DrainageError::input(format!(
            "line {line_no}: unsupported [STORAGE] curve type `{}` (only FUNCTIONAL supported)",
            tokens[4]
        )));
    }
    let coeff_a = parse_f64(tokens[5], "storage A", line_no)?;
    let exp_b = parse_f64(tokens[6], "storage B", line_no)?;
    let const_c = parse_f64(tokens[7], "storage C", line_no)?;
    // Area is A * depth^B + C, and storage nodes here have vertical walls.
    if coeff_a != 0.0 && exp_b.abs() > 1e-12 {
        return Err(DrainageError::input(format!(
            "line {line_no}: storage `{id}` has exponent B = {exp_b}; only a constant area (B = 0) is supported"
        )));
    }
    let area_m2 = coeff_a + const_c;
    Ok(PipeNodeSpec {
        id,
        invert_m,
        initial_depth_m,
        kind: PipeNodeKind::Storage {
            max_depth_m,
            area_m2,
        },
    })
}

fn parse_outfall_line(tokens: &[&str], line_no: usize) -> Result<PipeNodeSpec, DrainageError> {
    if tokens.len() < 3 {
        return Err(DrainageError::input(format!(
            "line {line_no}: [OUTFALLS] requires Name, Elevation, and Type"
        )));
    }
    let id = tokens[0].to_string();
    let invert_m = parse_f64(tokens[1], "outfall Elevation", line_no)?;
    let kind_str = tokens[2].to_ascii_uppercase();
    let (boundary, initial_depth_m) = match kind_str.as_str() {
        "FREE" | "NORMAL" => (PipeOutfallBoundary::Free, 0.0),
        "FIXED" => {
            if tokens.len() < 4 {
                return Err(DrainageError::input(format!(
                    "line {line_no}: FIXED outfall `{id}` requires a stage elevation"
                )));
            }
            let stage = parse_f64(tokens[3], "outfall FixedStage", line_no)?;
            (
                PipeOutfallBoundary::FixedStage(stage),
                (stage - invert_m).max(0.0),
            )
        }
        other => {
            return Err(DrainageError::input(format!(
                "line {line_no}: unsupported outfall type `{other}` on `{id}`"
            )));
        }
    };
    Ok(PipeNodeSpec {
        id,
        invert_m,
        initial_depth_m,
        kind: PipeNodeKind::Outfall { boundary },
    })
}

fn parse_conduit_line(tokens: &[&str], line_no: usize) -> Result<RawConduit, DrainageError> {
    if tokens.len() < 5 {
        return Err(DrainageError::input(format!(
            "line {line_no}: [CONDUITS] requires Name FromNode ToNode Length Roughness"
        )));
    }
    Ok(RawConduit {
        id: tokens[0].to_string(),
        from_node: tokens[1].to_string(),
        to_node: tokens[2].to_string(),
        length_m: parse_f64(tokens[3], "conduit Length", line_no)?,
        manning_n: parse_f64(tokens[4], "conduit Roughness", line_no)?,
        in_offset: parse_offset(tokens.get(5), "conduit InOffset", line_no)?,
        out_offset: parse_offset(tokens.get(6), "conduit OutOffset", line_no)?,
        initial_flow_raw: if tokens.len() >= 8 {
            parse_f64(tokens[7], "conduit InitFlow", line_no)?
        } else {
            0.0
        },
    })
}

fn parse_xsection_line(
    tokens: &[&str],
    line_no: usize,
) -> Result<(String, RawXSection), DrainageError> {
    if tokens.len() < 3 {
        return Err(DrainageError::input(format!(
            "line {line_no}: [XSECTIONS] requires Link Shape Geom1"
        )));
    }
    let link_id = tokens[0].to_string();
    let shape = tokens[1].to_ascii_uppercase();
    let geom1 = parse_f64(tokens[2], "xsection Geom1", line_no)?;
    let geom2 = if tokens.len() >= 4 {
        parse_f64(tokens[3], "xsection Geom2", line_no)?
    } else {
        0.0
    };
    let geom3 = if tokens.len() >= 5 {
        parse_f64(tokens[4], "xsection Geom3", line_no)?
    } else {
        0.0
    };
    let geom4 = if tokens.len() >= 6 {
        parse_f64(tokens[5], "xsection Geom4", line_no)?
    } else {
        0.0
    };
    if let Some(tok) = tokens.get(6)
        && parse_f64(tok, "xsection Barrels", line_no)? > 1.0
    {
        return Err(DrainageError::input(format!(
            "line {line_no}: link `{link_id}` has {tok} barrels; add one conduit per barrel instead"
        )));
    }
    Ok((
        link_id,
        RawXSection {
            shape,
            geom1,
            geom2,
            geom3,
            geom4,
        },
    ))
}

fn build_conduit_section(
    conduit_id: &str,
    xsec: &RawXSection,
) -> Result<PipeCrossSection, DrainageError> {
    match xsec.shape.as_str() {
        "CIRCULAR" => Ok(PipeCrossSection::Circular {
            diameter_m: xsec.geom1,
        }),
        "RECT_CLOSED" => Ok(PipeCrossSection::Box {
            width_m: xsec.geom2,
            height_m: xsec.geom1,
        }),
        "RECT_OPEN" => Ok(PipeCrossSection::RectangularOpen {
            bottom_width_m: xsec.geom2,
            max_depth_m: xsec.geom1,
        }),
        "TRAPEZOIDAL" => Ok(PipeCrossSection::Trapezoidal {
            bottom_width_m: xsec.geom2,
            left_slope: xsec.geom3,
            right_slope: xsec.geom4,
            max_depth_m: xsec.geom1,
        }),
        other => Err(DrainageError::input(format!(
            "conduit `{conduit_id}` has unsupported [XSECTIONS] shape `{other}`"
        ))),
    }
}

fn parse_weir_line(tokens: &[&str], line_no: usize) -> Result<RawWeir, DrainageError> {
    if tokens.len() < 6 {
        return Err(DrainageError::input(format!(
            "line {line_no}: [WEIRS] requires Name FromNode ToNode Type CrestHt Qcoeff"
        )));
    }
    let kind = match tokens[3].to_ascii_uppercase().as_str() {
        "TRANSVERSE" => WeirKind::Transverse,
        other => {
            return Err(DrainageError::input(format!(
                "line {line_no}: unsupported weir type `{other}` on `{}`",
                tokens[0]
            )));
        }
    };
    let crest = parse_offset(tokens.get(4), "weir CrestHt", line_no)?;
    let discharge_coeff = parse_f64(tokens[5], "weir Qcoeff", line_no)?;
    let flap_gate = parse_bool_gate(tokens.get(6));
    let end_contractions = if let Some(tok) = tokens.get(7) {
        tok.parse::<u32>().map_err(|_| {
            DrainageError::input(format!(
                "line {line_no}: invalid weir EndCon `{tok}` on `{}`",
                tokens[0]
            ))
        })?
    } else {
        0
    };
    Ok(RawWeir {
        id: tokens[0].to_string(),
        from_node: tokens[1].to_string(),
        to_node: tokens[2].to_string(),
        kind,
        crest,
        discharge_coeff,
        flap_gate,
        end_contractions,
    })
}

fn parse_orifice_line(tokens: &[&str], line_no: usize) -> Result<RawOrifice, DrainageError> {
    if tokens.len() < 6 {
        return Err(DrainageError::input(format!(
            "line {line_no}: [ORIFICES] requires Name FromNode ToNode Type Offset Qcoeff"
        )));
    }
    let kind = match tokens[3].to_ascii_uppercase().as_str() {
        "SIDE" => OrificeKind::Side,
        "BOTTOM" => OrificeKind::Bottom,
        other => {
            return Err(DrainageError::input(format!(
                "line {line_no}: unsupported orifice type `{other}` on `{}`",
                tokens[0]
            )));
        }
    };
    let offset = parse_offset(tokens.get(4), "orifice Offset", line_no)?;
    let discharge_coeff = parse_f64(tokens[5], "orifice Qcoeff", line_no)?;
    let flap_gate = parse_bool_gate(tokens.get(6));
    Ok(RawOrifice {
        id: tokens[0].to_string(),
        from_node: tokens[1].to_string(),
        to_node: tokens[2].to_string(),
        kind,
        offset,
        discharge_coeff,
        flap_gate,
    })
}

fn parse_inflow_line(tokens: &[&str], line_no: usize) -> Result<Option<RawInflow>, DrainageError> {
    if tokens.len() < 3 {
        return Err(DrainageError::input(format!(
            "line {line_no}: [INFLOWS] requires Node Constituent TimeSeries"
        )));
    }
    if !tokens[1].eq_ignore_ascii_case("FLOW") {
        // Non-hydraulic constituent (e.g. pollutant); ignore.
        return Ok(None);
    }
    let ts_tok = tokens[2].trim_matches('"');
    let series_name = if ts_tok.is_empty() || ts_tok.eq_ignore_ascii_case("NONE") {
        None
    } else {
        Some(ts_tok.to_string())
    };
    // SWMM columns: Node Constituent TimeSeries [Type Mfactor Sfactor Baseline]
    let scale_factor = if tokens.len() >= 6 {
        parse_f64(tokens[5], "inflow Sfactor", line_no)?
    } else {
        1.0
    };
    let baseline_raw = if tokens.len() >= 7 {
        parse_f64(tokens[6], "inflow Baseline", line_no)?
    } else {
        0.0
    };
    Ok(Some(RawInflow {
        node_id: tokens[0].to_string(),
        series_name,
        scale_factor,
        baseline_raw,
    }))
}

fn parse_timeseries_line(
    tokens: &[&str],
    line_no: usize,
    series_map: &mut BTreeMap<String, Vec<RawPoint>>,
) -> Result<(), DrainageError> {
    if tokens.len() < 3 {
        return Err(DrainageError::input(format!(
            "line {line_no}: [TIMESERIES] requires Name Time Value"
        )));
    }
    let name = tokens[0].to_string();
    let entry = series_map.entry(name).or_default();

    // `Name [Date] Time Value [Time Value ...]`. A date holds for later lines too.
    let (day, pair_tokens) = if is_date(tokens[1]) {
        (Some(parse_date(tokens[1], line_no)?), &tokens[2..])
    } else {
        (entry.last().and_then(|p| p.day), &tokens[1..])
    };
    let (pairs, remainder) = pair_tokens.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(DrainageError::input(format!(
            "line {line_no}: [TIMESERIES] must contain (Time, Value) pairs"
        )));
    }
    for [t_tok, v_tok] in pairs {
        let t_s = parse_time_s(t_tok, line_no)?;
        let val = parse_f64(v_tok, "timeseries Value", line_no)?;
        entry.push(RawPoint {
            day,
            time_s: t_s,
            value: val,
        });
    }
    Ok(())
}

fn resolve_zero_max_depths(nodes: &mut [PipeNodeSpec], conduits: &[PipeConduitSpec]) {
    let mut max_crown_depth: BTreeMap<String, f64> = BTreeMap::new();
    for c in conduits {
        let d_full = c.section.full_depth_m();
        let from_crown = c.in_offset_m + d_full;
        let to_crown = c.out_offset_m + d_full;
        max_crown_depth
            .entry(c.from_node.clone())
            .and_modify(|v| *v = v.max(from_crown))
            .or_insert(from_crown);
        max_crown_depth
            .entry(c.to_node.clone())
            .and_modify(|v| *v = v.max(to_crown))
            .or_insert(to_crown);
    }
    for node in nodes.iter_mut() {
        if let PipeNodeKind::Junction {
            ref mut max_depth_m,
            ..
        } = node.kind
            && *max_depth_m == 0.0
        {
            let auto_depth = max_crown_depth.get(&node.id).copied().unwrap_or(1.0);
            *max_depth_m = auto_depth.max(1.0);
        }
    }
}
