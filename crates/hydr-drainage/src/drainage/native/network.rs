//! Network specification, state, water-balance ledger, and snapshot types for `NativePipeNetwork`.

use super::super::DrainageError;
use super::geometry::PipeCrossSection;
use super::structures::{NodeInflowSpec, OrificeSpec, WeirSpec};
use std::collections::BTreeMap;

/// Stable numerical contract version for `NativePipeNetwork`.
pub const NATIVE_PIPE_CONTRACT_VERSION: &str = "hydr.native-pipe-drainage/1";

/// Stable checkpoint schema version for `NativePipeNetwork`.
pub const NATIVE_PIPE_SNAPSHOT_SCHEMA: &str = "hydr.native-pipe-drainage-snapshot/1";

/// Outfall hydraulic boundary condition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PipeOutfallBoundary {
    /// Free outfall at invert (unsubmerged outflow).
    Free,
    /// Fixed tailwater stage elevation in meters.
    FixedStage(f64),
}

/// Kind of node in a native pressurized-pipe drainage network.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PipeNodeKind {
    /// Manhole / junction with plan area, rim depth, optional surcharge allowance, and ponding area.
    Junction {
        /// Distance from node invert to street/rim elevation (`m`, `> 0`).
        max_depth_m: f64,
        /// Additional pressurized head permitted above `max_depth_m` before surface flooding (`m`, `>= 0`).
        surcharge_depth_m: f64,
        /// Minimum manhole shaft plan area (`m²`, `> 0`, e.g. `1.13` for a 1.2 m manhole).
        shaft_area_m2: f64,
        /// Surface ponding area if head exceeds `max_depth_m + surcharge_depth_m` (`0.0` = lost flooding).
        ponding_area_m2: f64,
    },
    /// Constant-area detention / storage node. Water above the rim is lost as flooding.
    Storage {
        /// Distance from invert to rim (`m`, `> 0`).
        max_depth_m: f64,
        /// Horizontal plan area (`m²`, `> 0`).
        area_m2: f64,
    },
    /// Network outfall node.
    Outfall {
        /// Outfall hydraulic boundary condition.
        boundary: PipeOutfallBoundary,
    },
}

/// Static specification of one network node.
#[derive(Clone, Debug, PartialEq)]
pub struct PipeNodeSpec {
    /// Unique node identifier.
    pub id: String,
    /// Node invert elevation in meters above the network vertical datum.
    pub invert_m: f64,
    /// Initial water depth above invert (`m`, `>= 0`).
    pub initial_depth_m: f64,
    /// Node type and geometry.
    pub kind: PipeNodeKind,
}

/// Static specification of one closed conduit connecting two nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct PipeConduitSpec {
    /// Unique conduit identifier.
    pub id: String,
    /// Upstream node identifier.
    pub from_node: String,
    /// Downstream node identifier.
    pub to_node: String,
    /// Conduit length (`m`, `> 0`).
    pub length_m: f64,
    /// Interior cross-section shape and dimensions.
    pub section: PipeCrossSection,
    /// Manning roughness coefficient `n` (`s/m^(1/3)`, `> 0`).
    pub manning_n: f64,
    /// Upstream invert offset above `from_node` invert (`m`, `>= 0`).
    pub in_offset_m: f64,
    /// Downstream invert offset above `to_node` invert (`m`, `>= 0`).
    pub out_offset_m: f64,
    /// Initial discharge (`m³/s`, positive `from_node -> to_node`).
    pub initial_flow_m3_per_s: f64,
}

/// Numerical controls for `NativePipeNetwork`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativePipeConfig {
    /// Gravitational acceleration (`m/s²`, default `9.81`).
    pub gravity: f64,
    /// Preissmann slot acoustic wave speed (`m/s`, default `10.0`).
    pub slot_celerity_m_per_s: f64,
    /// Maximum internal dynamic-wave substep (`s`, default `0.5`).
    pub max_substep_s: f64,
    /// Minimum dry depth threshold (`m`, default `1e-4`).
    pub dry_depth_m: f64,
}

impl Default for NativePipeConfig {
    fn default() -> Self {
        Self {
            gravity: 9.81,
            slot_celerity_m_per_s: 10.0,
            max_substep_s: 0.5,
            dry_depth_m: 1e-4,
        }
    }
}

impl NativePipeConfig {
    /// Validates numerical controls.
    pub fn validate(self) -> Result<(), DrainageError> {
        if !self.gravity.is_finite() || self.gravity <= 0.0 {
            return Err(DrainageError::input("gravity must be finite and > 0"));
        }
        if !self.slot_celerity_m_per_s.is_finite() || self.slot_celerity_m_per_s <= 0.0 {
            return Err(DrainageError::input(
                "slot_celerity_m_per_s must be finite and > 0",
            ));
        }
        if !self.max_substep_s.is_finite() || self.max_substep_s <= 0.0 {
            return Err(DrainageError::input("max_substep_s must be finite and > 0"));
        }
        if !self.dry_depth_m.is_finite() || self.dry_depth_m <= 0.0 {
            return Err(DrainageError::input("dry_depth_m must be finite and > 0"));
        }
        Ok(())
    }
}

/// Complete static specification of a native pressurized-pipe and open-channel drainage network.
#[derive(Clone, Debug, PartialEq)]
pub struct NativePipeNetworkSpec {
    /// Vertical datum identifier (e.g. `"NAVD88"`).
    pub vertical_datum: String,
    /// Network nodes (junctions, storage units, outfalls).
    pub nodes: Vec<PipeNodeSpec>,
    /// Closed conduits and open channels linking nodes.
    pub conduits: Vec<PipeConduitSpec>,
    /// Hydraulic weir control links.
    pub weirs: Vec<WeirSpec>,
    /// Hydraulic orifice control links.
    pub orifices: Vec<OrificeSpec>,
    /// Baseline and time-varying lateral inflow hydrographs assigned to nodes.
    pub inflows: Vec<NodeInflowSpec>,
    /// Numerical solver controls.
    pub config: NativePipeConfig,
}

/// Live hydraulic state of one node in SI units.
#[derive(Clone, Debug, PartialEq)]
pub struct NativePipeNodeState {
    /// Node identifier.
    pub id: String,
    /// Invert elevation (`m`).
    pub invert_m: f64,
    /// Water depth above invert (`m`).
    pub depth_m: f64,
    /// Hydraulic head `invert_m + depth_m` (`m`).
    pub head_m: f64,
    /// True when node head exceeds the maximum crown of connected closed conduits.
    pub surcharged: bool,
    /// Instantaneous surface flooding rate (`m³/s`, `>= 0`).
    pub flooding_m3_per_s: f64,
}

/// Live hydraulic state of one conduit or open channel in SI units.
#[derive(Clone, Debug, PartialEq)]
pub struct NativePipeConduitState {
    /// Conduit identifier.
    pub id: String,
    /// Discharge (`m³/s`, positive `from_node -> to_node`).
    pub flow_m3_per_s: f64,
    /// Midpoint flow depth (`m`).
    pub depth_m: f64,
    /// Current control setting in `[0.0, 1.0]`.
    pub setting: f64,
    /// True when midpoint depth exceeds closed-conduit crown (Preissmann slot active).
    pub pressurized: bool,
}

/// Live hydraulic state of one weir link in SI units.
#[derive(Clone, Debug, PartialEq)]
pub struct NativePipeWeirState {
    /// Weir identifier.
    pub id: String,
    /// Discharge (`m³/s`, positive `from_node -> to_node`).
    pub flow_m3_per_s: f64,
    /// Effective head above crest (`m`).
    pub head_over_crest_m: f64,
    /// Current control setting in `[0.0, 1.0]`.
    pub setting: f64,
    /// True when downstream head exceeds weir crest (Villemonte submergence active).
    pub submerged: bool,
}

/// Live hydraulic state of one orifice link in SI units.
#[derive(Clone, Debug, PartialEq)]
pub struct NativePipeOrificeState {
    /// Orifice identifier.
    pub id: String,
    /// Discharge (`m³/s`, positive `from_node -> to_node`).
    pub flow_m3_per_s: f64,
    /// Effective driving head `dH` (`m`).
    pub effective_head_m: f64,
    /// Current gate opening setting in `[0.0, 1.0]`.
    pub setting: f64,
    /// True when partially submerged and operating in weir-flow transition.
    pub weir_flow: bool,
}

/// Exact SI water-balance continuity ledger for `NativePipeNetwork`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativePipeLedger {
    /// Initial stored network water volume (`m³`).
    pub initial_storage_m3: f64,
    /// Current stored network water volume (`m³`).
    pub final_storage_m3: f64,
    /// Cumulative external lateral inflow (`m³`, net signed).
    pub lateral_inflow_m3: f64,
    /// Cumulative outflow leaving through outfall nodes (`m³`).
    pub outfall_outflow_m3: f64,
    /// Cumulative unponded surface flooding loss (`m³`).
    pub flooding_loss_m3: f64,
    /// Mass conservation residual `(final - initial) - (lateral - outfall - flooding)` (`m³`).
    pub residual_m3: f64,
}

/// Complete live state of `NativePipeNetwork`.
#[derive(Clone, Debug, PartialEq)]
pub struct NativePipeState {
    /// Current simulation time (`s`).
    pub time_s: f64,
    /// Node states in setup order.
    pub nodes: Vec<NativePipeNodeState>,
    /// Conduit states in setup order.
    pub conduits: Vec<NativePipeConduitState>,
    /// Weir states in setup order.
    pub weirs: Vec<NativePipeWeirState>,
    /// Orifice states in setup order.
    pub orifices: Vec<NativePipeOrificeState>,
    /// Cumulative SI water-balance ledger.
    pub ledger: NativePipeLedger,
}

/// Portable complete checkpoint for `NativePipeNetwork`.
#[derive(Clone, Debug, PartialEq)]
pub struct NativePipeSnapshotData {
    /// Schema identifier (`NATIVE_PIPE_SNAPSHOT_SCHEMA`).
    pub schema: String,
    /// Contract identifier (`NATIVE_PIPE_CONTRACT_VERSION`).
    pub contract: String,
    /// Vertical datum identifier.
    pub vertical_datum: String,
    /// Simulation time (`s`).
    pub time_s: f64,
    /// Node water depths (`m`).
    pub node_depths_m: Vec<f64>,
    /// Conduit discharges (`m³/s`).
    pub conduit_flows_m3_per_s: Vec<f64>,
    /// Conduit control settings in `[0.0, 1.0]`.
    pub conduit_settings: Vec<f64>,
    /// Weir discharges (`m³/s`).
    pub weir_flows_m3_per_s: Vec<f64>,
    /// Weir control settings in `[0.0, 1.0]`.
    pub weir_settings: Vec<f64>,
    /// Orifice discharges (`m³/s`).
    pub orifice_flows_m3_per_s: Vec<f64>,
    /// Orifice control settings in `[0.0, 1.0]`.
    pub orifice_settings: Vec<f64>,
    /// Cumulative SI continuity ledger.
    pub ledger: NativePipeLedger,
}

pub(super) struct ValidatedTopology {
    pub(super) node_index: BTreeMap<String, usize>,
    pub(super) conduit_index: BTreeMap<String, usize>,
    pub(super) weir_index: BTreeMap<String, usize>,
    pub(super) orifice_index: BTreeMap<String, usize>,
    pub(super) conduit_links: Vec<(usize, usize)>,
    pub(super) weir_links: Vec<(usize, usize)>,
    pub(super) orifice_links: Vec<(usize, usize)>,
    pub(super) inflow_nodes: Vec<usize>,
    pub(super) node_crown_m: Vec<f64>,
}

impl NativePipeNetworkSpec {
    pub(super) fn validate_topology(&self) -> Result<ValidatedTopology, DrainageError> {
        if self.vertical_datum.trim().is_empty() {
            return Err(DrainageError::input("vertical_datum must not be empty"));
        }
        self.config.validate()?;
        if self.nodes.is_empty() {
            return Err(DrainageError::input(
                "native pipe network requires at least one node",
            ));
        }
        let mut node_index = BTreeMap::new();
        let mut node_crown_m = Vec::with_capacity(self.nodes.len());
        let mut has_closed_conduit = vec![false; self.nodes.len()];
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.id.trim().is_empty() {
                return Err(DrainageError::input("node id must not be empty"));
            }
            if node_index.insert(node.id.clone(), idx).is_some() {
                return Err(DrainageError::input(format!(
                    "duplicate node id `{}`",
                    node.id
                )));
            }
            if !node.invert_m.is_finite()
                || !node.initial_depth_m.is_finite()
                || node.initial_depth_m < 0.0
            {
                return Err(DrainageError::input(format!(
                    "node `{}` has invalid invert or initial_depth_m",
                    node.id
                )));
            }
            match node.kind {
                PipeNodeKind::Junction {
                    max_depth_m,
                    surcharge_depth_m,
                    shaft_area_m2,
                    ponding_area_m2,
                } if !max_depth_m.is_finite()
                    || max_depth_m <= 0.0
                    || !surcharge_depth_m.is_finite()
                    || surcharge_depth_m < 0.0
                    || !shaft_area_m2.is_finite()
                    || shaft_area_m2 <= 0.0
                    || !ponding_area_m2.is_finite()
                    || ponding_area_m2 < 0.0 =>
                {
                    return Err(DrainageError::input(format!(
                        "junction `{}` has invalid geometry parameters",
                        node.id
                    )));
                }
                PipeNodeKind::Storage {
                    max_depth_m,
                    area_m2,
                } if !max_depth_m.is_finite()
                    || max_depth_m <= 0.0
                    || !area_m2.is_finite()
                    || area_m2 <= 0.0 =>
                {
                    return Err(DrainageError::input(format!(
                        "storage node `{}` has invalid geometry parameters",
                        node.id
                    )));
                }
                PipeNodeKind::Outfall {
                    boundary: PipeOutfallBoundary::FixedStage(stage),
                } if !stage.is_finite() => {
                    return Err(DrainageError::input(format!(
                        "outfall `{}` has non-finite FixedStage",
                        node.id
                    )));
                }
                _ => {}
            }
            node_crown_m.push(node.invert_m);
        }

        let mut all_link_ids = std::collections::BTreeSet::new();
        let mut conduit_index = BTreeMap::new();
        let mut conduit_links = Vec::with_capacity(self.conduits.len());
        for (idx, c) in self.conduits.iter().enumerate() {
            if c.id.trim().is_empty() {
                return Err(DrainageError::input("conduit id must not be empty"));
            }
            if !all_link_ids.insert(c.id.clone()) {
                return Err(DrainageError::input(format!(
                    "duplicate link id `{}`",
                    c.id
                )));
            }
            conduit_index.insert(c.id.clone(), idx);
            c.section.validate()?;
            if !c.length_m.is_finite()
                || c.length_m <= 0.0
                || !c.manning_n.is_finite()
                || c.manning_n <= 0.0
                || !c.in_offset_m.is_finite()
                || c.in_offset_m < 0.0
                || !c.out_offset_m.is_finite()
                || c.out_offset_m < 0.0
                || !c.initial_flow_m3_per_s.is_finite()
            {
                return Err(DrainageError::input(format!(
                    "conduit `{}` has invalid length, roughness, offset, or initial flow",
                    c.id
                )));
            }
            let Some(&from) = node_index.get(&c.from_node) else {
                return Err(DrainageError::input(format!(
                    "conduit `{}` references unknown from_node `{}`",
                    c.id, c.from_node
                )));
            };
            let Some(&to) = node_index.get(&c.to_node) else {
                return Err(DrainageError::input(format!(
                    "conduit `{}` references unknown to_node `{}`",
                    c.id, c.to_node
                )));
            };
            if from == to {
                return Err(DrainageError::input(format!(
                    "conduit `{}` cannot connect node `{}` to itself",
                    c.id, c.from_node
                )));
            }
            if c.section.is_closed() {
                let d_full = c.section.full_depth_m();
                node_crown_m[from] =
                    node_crown_m[from].max(self.nodes[from].invert_m + c.in_offset_m + d_full);
                node_crown_m[to] =
                    node_crown_m[to].max(self.nodes[to].invert_m + c.out_offset_m + d_full);
                has_closed_conduit[from] = true;
                has_closed_conduit[to] = true;
            }
            conduit_links.push((from, to));
        }

        for (i, closed) in has_closed_conduit.iter().enumerate() {
            if !closed {
                node_crown_m[i] = f64::INFINITY;
            }
        }

        let mut weir_index = BTreeMap::new();
        let mut weir_links = Vec::with_capacity(self.weirs.len());
        for (idx, w) in self.weirs.iter().enumerate() {
            w.validate()?;
            if !all_link_ids.insert(w.id.clone()) {
                return Err(DrainageError::input(format!(
                    "duplicate link id `{}`",
                    w.id
                )));
            }
            weir_index.insert(w.id.clone(), idx);
            let Some(&from) = node_index.get(&w.from_node) else {
                return Err(DrainageError::input(format!(
                    "weir `{}` references unknown from_node `{}`",
                    w.id, w.from_node
                )));
            };
            let Some(&to) = node_index.get(&w.to_node) else {
                return Err(DrainageError::input(format!(
                    "weir `{}` references unknown to_node `{}`",
                    w.id, w.to_node
                )));
            };
            if from == to {
                return Err(DrainageError::input(format!(
                    "weir `{}` cannot connect node `{}` to itself",
                    w.id, w.from_node
                )));
            }
            weir_links.push((from, to));
        }

        let mut orifice_index = BTreeMap::new();
        let mut orifice_links = Vec::with_capacity(self.orifices.len());
        for (idx, o) in self.orifices.iter().enumerate() {
            o.validate()?;
            if !all_link_ids.insert(o.id.clone()) {
                return Err(DrainageError::input(format!(
                    "duplicate link id `{}`",
                    o.id
                )));
            }
            orifice_index.insert(o.id.clone(), idx);
            let Some(&from) = node_index.get(&o.from_node) else {
                return Err(DrainageError::input(format!(
                    "orifice `{}` references unknown from_node `{}`",
                    o.id, o.from_node
                )));
            };
            let Some(&to) = node_index.get(&o.to_node) else {
                return Err(DrainageError::input(format!(
                    "orifice `{}` references unknown to_node `{}`",
                    o.id, o.to_node
                )));
            };
            if from == to {
                return Err(DrainageError::input(format!(
                    "orifice `{}` cannot connect node `{}` to itself",
                    o.id, o.from_node
                )));
            }
            orifice_links.push((from, to));
        }

        let mut inflow_nodes = Vec::with_capacity(self.inflows.len());
        for inflow in &self.inflows {
            inflow.validate()?;
            let Some(&idx) = node_index.get(&inflow.node_id) else {
                return Err(DrainageError::input(format!(
                    "inflow references unknown node `{}`",
                    inflow.node_id
                )));
            };
            inflow_nodes.push(idx);
        }

        Ok(ValidatedTopology {
            node_index,
            conduit_index,
            weir_index,
            orifice_index,
            conduit_links,
            weir_links,
            orifice_links,
            inflow_nodes,
            node_crown_m,
        })
    }
}
