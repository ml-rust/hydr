//! Link-node 1D dynamic-wave Preissmann-slot pressurized-pipe and open-channel solver engine.

use super::super::DrainageError;
use super::inp_parser::parse_swmm_inp;
use super::network::{
    NATIVE_PIPE_CONTRACT_VERSION, NATIVE_PIPE_SNAPSHOT_SCHEMA, NativePipeConduitState,
    NativePipeLedger, NativePipeNetworkSpec, NativePipeNodeState, NativePipeOrificeState,
    NativePipeSnapshotData, NativePipeState, NativePipeWeirState, PipeNodeKind,
    PipeOutfallBoundary,
};
use super::structures::{evaluate_orifice_flow, evaluate_weir_flow};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
struct ResolvedLink {
    from: usize,
    to: usize,
}

/// Pure-Rust 1D dynamic-wave pressurized-pipe, open-channel, and control-structure drainage solver.
#[derive(Clone, Debug)]
pub struct NativePipeNetwork {
    spec: NativePipeNetworkSpec,
    node_index: BTreeMap<String, usize>,
    conduit_index: BTreeMap<String, usize>,
    weir_index: BTreeMap<String, usize>,
    orifice_index: BTreeMap<String, usize>,
    resolved_conduits: Vec<ResolvedLink>,
    resolved_weirs: Vec<ResolvedLink>,
    resolved_orifices: Vec<ResolvedLink>,
    inflow_nodes: Vec<usize>,
    node_crown_m: Vec<f64>,
    time_s: f64,
    node_depths_m: Vec<f64>,
    conduit_flows: Vec<f64>,
    conduit_settings: Vec<f64>,
    weir_flows: Vec<f64>,
    weir_settings: Vec<f64>,
    orifice_flows: Vec<f64>,
    orifice_settings: Vec<f64>,
    node_flooding_rate: Vec<f64>,
    ledger: NativePipeLedger,
}

/// Type alias for the pure-Rust native drainage model.
pub type NativeDrainageModel = NativePipeNetwork;

impl NativePipeNetwork {
    /// Constructs and validates a pure-Rust pressurized-pipe and open-channel drainage network.
    pub fn new(spec: NativePipeNetworkSpec) -> Result<Self, DrainageError> {
        let topo = spec.validate_topology()?;
        let node_depths_m: Vec<f64> = spec.nodes.iter().map(|n| n.initial_depth_m).collect();
        let resolved_conduits: Vec<ResolvedLink> = topo
            .conduit_links
            .into_iter()
            .map(|(from, to)| ResolvedLink { from, to })
            .collect();
        let resolved_weirs: Vec<ResolvedLink> = topo
            .weir_links
            .into_iter()
            .map(|(from, to)| ResolvedLink { from, to })
            .collect();
        let resolved_orifices: Vec<ResolvedLink> = topo
            .orifice_links
            .into_iter()
            .map(|(from, to)| ResolvedLink { from, to })
            .collect();
        let conduit_flows: Vec<f64> = spec
            .conduits
            .iter()
            .map(|c| c.initial_flow_m3_per_s)
            .collect();
        let conduit_settings = vec![1.0; spec.conduits.len()];
        let weir_flows = vec![0.0; spec.weirs.len()];
        let weir_settings = vec![1.0; spec.weirs.len()];
        let orifice_flows = vec![0.0; spec.orifices.len()];
        let orifice_settings = vec![1.0; spec.orifices.len()];

        let n_nodes = spec.nodes.len();
        let mut net = Self {
            spec,
            node_index: topo.node_index,
            conduit_index: topo.conduit_index,
            weir_index: topo.weir_index,
            orifice_index: topo.orifice_index,
            resolved_conduits,
            resolved_weirs,
            resolved_orifices,
            inflow_nodes: topo.inflow_nodes,
            node_crown_m: topo.node_crown_m,
            time_s: 0.0,
            node_depths_m,
            conduit_flows,
            conduit_settings,
            weir_flows,
            weir_settings,
            orifice_flows,
            orifice_settings,
            node_flooding_rate: vec![0.0; n_nodes],
            ledger: NativePipeLedger {
                initial_storage_m3: 0.0,
                final_storage_m3: 0.0,
                lateral_inflow_m3: 0.0,
                outfall_outflow_m3: 0.0,
                flooding_loss_m3: 0.0,
                residual_m3: 0.0,
            },
        };
        let init_vol = net.total_storage_m3();
        net.ledger.initial_storage_m3 = init_vol;
        net.ledger.final_storage_m3 = init_vol;
        Ok(net)
    }

    /// Parses an SI-unit `.inp` network string and constructs a runnable pure-Rust solver.
    pub fn from_inp_str(src: &str) -> Result<Self, DrainageError> {
        let spec = parse_swmm_inp(src)?;
        Self::new(spec)
    }

    /// Network specification.
    pub fn spec(&self) -> &NativePipeNetworkSpec {
        &self.spec
    }

    /// Current accepted simulation time (`s`).
    pub fn time_s(&self) -> f64 {
        self.time_s
    }

    /// Looks up a node index by identifier.
    pub fn node_index(&self, id: &str) -> Option<usize> {
        self.node_index.get(id).copied()
    }

    /// Looks up a conduit index by identifier.
    pub fn conduit_index(&self, id: &str) -> Option<usize> {
        self.conduit_index.get(id).copied()
    }

    /// Looks up a weir index by identifier.
    pub fn weir_index(&self, id: &str) -> Option<usize> {
        self.weir_index.get(id).copied()
    }

    /// Looks up an orifice index by identifier.
    pub fn orifice_index(&self, id: &str) -> Option<usize> {
        self.orifice_index.get(id).copied()
    }

    /// Projects the current live hydraulic state in SI units.
    pub fn state(&self) -> NativePipeState {
        let cfg = self.spec.config;
        let nodes = self
            .spec
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let d = self.node_depths_m[i];
                let head = n.invert_m + d;
                NativePipeNodeState {
                    id: n.id.clone(),
                    invert_m: n.invert_m,
                    depth_m: d,
                    head_m: head,
                    surcharged: head > self.node_crown_m[i] + 1e-6,
                    flooding_m3_per_s: self.node_flooding_rate[i],
                }
            })
            .collect();
        let conduits = self
            .spec
            .conduits
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let r = &self.resolved_conduits[k];
                let y_mid = self.conduit_mid_depth(k, r);
                let hyd = c
                    .section
                    .hydraulics(y_mid, cfg.gravity, cfg.slot_celerity_m_per_s);
                NativePipeConduitState {
                    id: c.id.clone(),
                    flow_m3_per_s: self.conduit_flows[k],
                    depth_m: y_mid,
                    setting: self.conduit_settings[k],
                    pressurized: hyd.pressurized,
                }
            })
            .collect();
        let weirs = self
            .spec
            .weirs
            .iter()
            .enumerate()
            .map(|(k, w)| {
                let r = &self.resolved_weirs[k];
                let h_from = self.spec.nodes[r.from].invert_m + self.node_depths_m[r.from];
                let h_to = self.spec.nodes[r.to].invert_m + self.node_depths_m[r.to];
                let eval = evaluate_weir_flow(
                    w,
                    self.spec.nodes[r.from].invert_m,
                    h_from,
                    h_to,
                    self.weir_settings[k],
                );
                NativePipeWeirState {
                    id: w.id.clone(),
                    flow_m3_per_s: self.weir_flows[k],
                    head_over_crest_m: eval.head_over_crest_m,
                    setting: self.weir_settings[k],
                    submerged: eval.submerged,
                }
            })
            .collect();
        let orifices = self
            .spec
            .orifices
            .iter()
            .enumerate()
            .map(|(k, o)| {
                let r = &self.resolved_orifices[k];
                let h_from = self.spec.nodes[r.from].invert_m + self.node_depths_m[r.from];
                let h_to = self.spec.nodes[r.to].invert_m + self.node_depths_m[r.to];
                let eval = evaluate_orifice_flow(
                    o,
                    self.spec.nodes[r.from].invert_m,
                    h_from,
                    h_to,
                    self.orifice_settings[k],
                    cfg.gravity,
                );
                NativePipeOrificeState {
                    id: o.id.clone(),
                    flow_m3_per_s: self.orifice_flows[k],
                    effective_head_m: eval.effective_head_m,
                    setting: self.orifice_settings[k],
                    weir_flow: eval.weir_flow,
                }
            })
            .collect();
        NativePipeState {
            time_s: self.time_s,
            nodes,
            conduits,
            weirs,
            orifices,
            ledger: self.ledger,
        }
    }

    /// Advances the network to `target_s` using configured node inflow hydrographs and commits.
    pub fn run_to(&mut self, target_s: f64) -> Result<NativePipeState, DrainageError> {
        let trial = self.trial_to(target_s, &[], &[])?;
        Ok(trial.accept())
    }

    /// Runs a transactional trial step to `target_s` under per-node lateral inflows (`(node_idx, m³/s)`)
    /// and optional conduit control settings (`(conduit_idx, setting in [0, 1])`).
    ///
    /// Configured [`NativePipeNetworkSpec::inflows`] hydrographs are automatically evaluated at
    /// every substep midpoint and added to `lateral_inflows`.
    /// Call [`NativePipeTrial::accept`] to commit. Dropping without accepting leaves `self` unchanged.
    pub fn trial_to<'a>(
        &'a mut self,
        target_s: f64,
        lateral_inflows: &[(usize, f64)],
        conduit_commands: &[(usize, f64)],
    ) -> Result<NativePipeTrial<'a>, DrainageError> {
        self.trial_to_with_structures(target_s, lateral_inflows, conduit_commands, &[], &[])
    }

    /// Runs a transactional trial step with explicit conduit, weir, and orifice control settings.
    pub fn trial_to_with_structures<'a>(
        &'a mut self,
        target_s: f64,
        lateral_inflows: &[(usize, f64)],
        conduit_commands: &[(usize, f64)],
        weir_commands: &[(usize, f64)],
        orifice_commands: &[(usize, f64)],
    ) -> Result<NativePipeTrial<'a>, DrainageError> {
        if !target_s.is_finite() || target_s <= self.time_s {
            return Err(DrainageError::input(format!(
                "target_s ({target_s}) must be finite and > time_s ({})",
                self.time_s
            )));
        }
        let n_nodes = self.spec.nodes.len();
        let mut q_lat = vec![0.0_f64; n_nodes];
        for &(idx, rate) in lateral_inflows {
            if idx >= n_nodes || !rate.is_finite() {
                return Err(DrainageError::input(format!(
                    "invalid lateral inflow (node={idx}, rate={rate})"
                )));
            }
            q_lat[idx] += rate;
        }

        let mut candidate = self.clone();
        for &(idx, setting) in conduit_commands {
            if idx >= candidate.conduit_settings.len()
                || !setting.is_finite()
                || !(0.0..=1.0).contains(&setting)
            {
                return Err(DrainageError::input(format!(
                    "invalid conduit command (conduit={idx}, setting={setting})"
                )));
            }
            // Stored flows are the throttled ones, so they follow the new setting.
            let old = candidate.conduit_settings[idx];
            if old > 0.0 {
                candidate.conduit_flows[idx] *= setting / old;
            }
            candidate.conduit_settings[idx] = setting;
        }
        for &(idx, setting) in weir_commands {
            if idx >= candidate.weir_settings.len()
                || !setting.is_finite()
                || !(0.0..=1.0).contains(&setting)
            {
                return Err(DrainageError::input(format!(
                    "invalid weir command (weir={idx}, setting={setting})"
                )));
            }
            candidate.weir_settings[idx] = setting;
        }
        for &(idx, setting) in orifice_commands {
            if idx >= candidate.orifice_settings.len()
                || !setting.is_finite()
                || !(0.0..=1.0).contains(&setting)
            {
                return Err(DrainageError::input(format!(
                    "invalid orifice command (orifice={idx}, setting={setting})"
                )));
            }
            candidate.orifice_settings[idx] = setting;
        }

        let start_s = self.time_s;
        let total_dt = target_s - start_s;
        let substeps = (total_dt / self.spec.config.max_substep_s).ceil().max(1.0) as usize;
        let dt = total_dt / (substeps as f64);
        for step in 0..substeps {
            let t_mid = start_s + (step as f64 + 0.5) * dt;
            candidate.step_substep(dt, t_mid, &q_lat);
        }
        candidate.time_s = target_s;
        let final_vol = candidate.total_storage_m3();
        candidate.ledger.final_storage_m3 = final_vol;
        let net = candidate.ledger.lateral_inflow_m3
            - candidate.ledger.outfall_outflow_m3
            - candidate.ledger.flooding_loss_m3;
        candidate.ledger.residual_m3 = (final_vol - candidate.ledger.initial_storage_m3) - net;

        Ok(NativePipeTrial {
            parent: self,
            candidate,
        })
    }

    /// Exports a portable complete checkpoint.
    pub fn snapshot_data(&self) -> NativePipeSnapshotData {
        NativePipeSnapshotData {
            schema: NATIVE_PIPE_SNAPSHOT_SCHEMA.to_string(),
            contract: NATIVE_PIPE_CONTRACT_VERSION.to_string(),
            vertical_datum: self.spec.vertical_datum.clone(),
            time_s: self.time_s,
            node_depths_m: self.node_depths_m.clone(),
            conduit_flows_m3_per_s: self.conduit_flows.clone(),
            conduit_settings: self.conduit_settings.clone(),
            weir_flows_m3_per_s: self.weir_flows.clone(),
            weir_settings: self.weir_settings.clone(),
            orifice_flows_m3_per_s: self.orifice_flows.clone(),
            orifice_settings: self.orifice_settings.clone(),
            ledger: self.ledger,
        }
    }

    /// Atomically imports a previously exported checkpoint.
    pub fn import_snapshot(&mut self, data: &NativePipeSnapshotData) -> Result<(), DrainageError> {
        if data.schema != NATIVE_PIPE_SNAPSHOT_SCHEMA {
            return Err(DrainageError::input(format!(
                "snapshot schema `{}` does not match `{NATIVE_PIPE_SNAPSHOT_SCHEMA}`",
                data.schema
            )));
        }
        if data.contract != NATIVE_PIPE_CONTRACT_VERSION {
            return Err(DrainageError::input(format!(
                "snapshot contract `{}` does not match `{NATIVE_PIPE_CONTRACT_VERSION}`",
                data.contract
            )));
        }
        if data.vertical_datum != self.spec.vertical_datum {
            return Err(DrainageError::input(format!(
                "snapshot vertical_datum `{}` disagrees with `{}`",
                data.vertical_datum, self.spec.vertical_datum
            )));
        }
        if data.node_depths_m.len() != self.node_depths_m.len()
            || data.conduit_flows_m3_per_s.len() != self.conduit_flows.len()
            || data.conduit_settings.len() != self.conduit_settings.len()
            || data.weir_flows_m3_per_s.len() != self.weir_flows.len()
            || data.weir_settings.len() != self.weir_settings.len()
            || data.orifice_flows_m3_per_s.len() != self.orifice_flows.len()
            || data.orifice_settings.len() != self.orifice_settings.len()
            || !data.time_s.is_finite()
            || data
                .node_depths_m
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
            || data.conduit_flows_m3_per_s.iter().any(|v| !v.is_finite())
            || data
                .conduit_settings
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            || data.weir_flows_m3_per_s.iter().any(|v| !v.is_finite())
            || data
                .weir_settings
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            || data.orifice_flows_m3_per_s.iter().any(|v| !v.is_finite())
            || data
                .orifice_settings
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(DrainageError::input(
                "snapshot lengths or values are invalid",
            ));
        }
        self.time_s = data.time_s;
        self.node_depths_m = data.node_depths_m.clone();
        self.conduit_flows = data.conduit_flows_m3_per_s.clone();
        self.conduit_settings = data.conduit_settings.clone();
        self.weir_flows = data.weir_flows_m3_per_s.clone();
        self.weir_settings = data.weir_settings.clone();
        self.orifice_flows = data.orifice_flows_m3_per_s.clone();
        self.orifice_settings = data.orifice_settings.clone();
        self.ledger = data.ledger;
        self.node_flooding_rate.fill(0.0);
        Ok(())
    }

    fn conduit_mid_depth(&self, k: usize, r: &ResolvedLink) -> f64 {
        let c = &self.spec.conduits[k];
        let h_from = self.spec.nodes[r.from].invert_m + self.node_depths_m[r.from];
        let h_to = self.spec.nodes[r.to].invert_m + self.node_depths_m[r.to];
        let y_from = (h_from - (self.spec.nodes[r.from].invert_m + c.in_offset_m)).max(0.0);
        let y_to = (h_to - (self.spec.nodes[r.to].invert_m + c.out_offset_m)).max(0.0);
        0.5 * (y_from + y_to)
    }

    fn node_storage_m3(&self, i: usize, depth_m: f64) -> f64 {
        let d = depth_m.max(0.0);
        match self.spec.nodes[i].kind {
            PipeNodeKind::Junction {
                max_depth_m,
                surcharge_depth_m,
                shaft_area_m2,
                ponding_area_m2,
            } => {
                let cap = max_depth_m + surcharge_depth_m;
                if d <= cap {
                    shaft_area_m2 * d
                } else {
                    shaft_area_m2 * cap + ponding_area_m2 * (d - cap)
                }
            }
            PipeNodeKind::Storage { area_m2, .. } => area_m2 * d,
            PipeNodeKind::Outfall { .. } => 0.0,
        }
    }

    fn node_effective_area(&self, idx: usize, surf_area: f64) -> Option<f64> {
        match self.spec.nodes[idx].kind {
            PipeNodeKind::Outfall { .. } => None,
            PipeNodeKind::Junction {
                max_depth_m,
                surcharge_depth_m,
                shaft_area_m2,
                ponding_area_m2,
            } => {
                let cap = max_depth_m + surcharge_depth_m;
                let base = if self.node_depths_m[idx] > cap && ponding_area_m2 > 0.0 {
                    ponding_area_m2
                } else {
                    shaft_area_m2
                };
                Some((base + surf_area).max(1e-4))
            }
            PipeNodeKind::Storage { area_m2, .. } => Some((area_m2 + surf_area).max(1e-4)),
        }
    }

    fn limit_structure_flow(
        &self,
        link: &ResolvedLink,
        h_from: f64,
        h_to: f64,
        q_raw: f64,
        dt: f64,
        surf_area: &[f64],
    ) -> f64 {
        let dh = (h_from - h_to).abs();
        let a_from = self.node_effective_area(link.from, surf_area[link.from]);
        let a_to = self.node_effective_area(link.to, surf_area[link.to]);
        let a_eq = match (a_from, a_to) {
            (Some(af), Some(at)) => Some((af * at) / (af + at)),
            (Some(af), None) => Some(af),
            (None, Some(at)) => Some(at),
            (None, None) => None,
        };
        if let Some(aeq) = a_eq {
            let q_max = 0.9 * aeq * dh / dt;
            q_raw.clamp(-q_max, q_max)
        } else {
            q_raw
        }
    }

    fn total_storage_m3(&self) -> f64 {
        let cfg = self.spec.config;
        let mut vol = 0.0_f64;
        for i in 0..self.spec.nodes.len() {
            vol += self.node_storage_m3(i, self.node_depths_m[i]);
        }
        for (k, c) in self.spec.conduits.iter().enumerate() {
            let y_mid = self.conduit_mid_depth(k, &self.resolved_conduits[k]);
            let hyd = c
                .section
                .hydraulics(y_mid, cfg.gravity, cfg.slot_celerity_m_per_s);
            vol += hyd.area_m2 * c.length_m;
        }
        vol
    }

    fn step_substep(&mut self, dt: f64, t_mid: f64, q_lat_explicit: &[f64]) {
        let cfg = self.spec.config;
        let g = cfg.gravity;
        let n_nodes = self.spec.nodes.len();
        let mut net_inflow = vec![0.0_f64; n_nodes];
        let mut surf_area = vec![0.0_f64; n_nodes];

        // 1. Update conduit & open-channel discharges via semi-implicit dynamic-wave momentum.
        for (k, c) in self.spec.conduits.iter().enumerate() {
            let r = &self.resolved_conduits[k];
            let setting = self.conduit_settings[k];
            let h_from = self.spec.nodes[r.from].invert_m + self.node_depths_m[r.from];
            let h_to = self.spec.nodes[r.to].invert_m + self.node_depths_m[r.to];
            let z_from = self.spec.nodes[r.from].invert_m + c.in_offset_m;
            let z_to = self.spec.nodes[r.to].invert_m + c.out_offset_m;
            let y_from = (h_from - z_from).max(0.0);
            let y_to = (h_to - z_to).max(0.0);
            let y_mid = 0.5 * (y_from + y_to);
            let hyd = c.section.hydraulics(y_mid, g, cfg.slot_celerity_m_per_s);
            let half_pipe_area = 0.5 * hyd.top_width_m * c.length_m;
            surf_area[r.from] += half_pipe_area;
            surf_area[r.to] += half_pipe_area;

            let q_next = if setting <= 0.0 || (y_from < cfg.dry_depth_m && y_to < cfg.dry_depth_m) {
                0.0
            } else {
                let eff_h_from = h_from.max(z_from);
                let eff_h_to = h_to.max(z_to);
                let area = hyd.area_m2.max(1e-6);
                let rh = hyd.hydraulic_radius_m.max(1e-4);
                // Momentum acts on the open conduit's flow, and the setting then scales it.
                // Scaling the previous flow again would cut it once per substep.
                let q_prev = self.conduit_flows[k] / setting;
                let num = q_prev - g * area * (dt / c.length_m) * (eff_h_to - eff_h_from);
                let drag =
                    g * c.manning_n * c.manning_n * q_prev.abs() * dt / (area * rh.powf(4.0 / 3.0));
                let mut q = setting * num / (1.0 + drag);
                // Prevent outflow from a dry upstream node or reverse flow from a dry downstream node.
                if (q > 0.0 && y_from < cfg.dry_depth_m) || (q < 0.0 && y_to < cfg.dry_depth_m) {
                    q = 0.0;
                }
                q
            };
            self.conduit_flows[k] = q_next;
            net_inflow[r.from] -= q_next;
            net_inflow[r.to] += q_next;
        }

        // 2. Evaluate hydraulic weir control links.
        for (k, w) in self.spec.weirs.iter().enumerate() {
            let r = &self.resolved_weirs[k];
            let from_inv = self.spec.nodes[r.from].invert_m;
            let h_from = from_inv + self.node_depths_m[r.from];
            let h_to = self.spec.nodes[r.to].invert_m + self.node_depths_m[r.to];
            let eval = evaluate_weir_flow(w, from_inv, h_from, h_to, self.weir_settings[k]);
            let q = self.limit_structure_flow(r, h_from, h_to, eval.flow_m3_per_s, dt, &surf_area);
            self.weir_flows[k] = q;
            net_inflow[r.from] -= q;
            net_inflow[r.to] += q;
        }

        // 3. Evaluate hydraulic orifice control links.
        for (k, o) in self.spec.orifices.iter().enumerate() {
            let r = &self.resolved_orifices[k];
            let from_inv = self.spec.nodes[r.from].invert_m;
            let h_from = from_inv + self.node_depths_m[r.from];
            let h_to = self.spec.nodes[r.to].invert_m + self.node_depths_m[r.to];
            let eval =
                evaluate_orifice_flow(o, from_inv, h_from, h_to, self.orifice_settings[k], g);
            let q = self.limit_structure_flow(r, h_from, h_to, eval.flow_m3_per_s, dt, &surf_area);
            self.orifice_flows[k] = q;
            net_inflow[r.from] -= q;
            net_inflow[r.to] += q;
        }

        // 4. Combine explicit lateral inflows with configured hydrograph inflows at t_mid.
        let mut q_lat = q_lat_explicit.to_vec();
        for (idx, inflow) in self.spec.inflows.iter().enumerate() {
            let node_idx = self.inflow_nodes[idx];
            q_lat[node_idx] += inflow.flow_at(t_mid);
        }

        // 5. Update node depths via continuity equation & track exact outfall/flooding volumes.
        for (i, node) in self.spec.nodes.iter().enumerate() {
            self.node_flooding_rate[i] = 0.0;
            let q_total = net_inflow[i] + q_lat[i];
            match node.kind {
                PipeNodeKind::Outfall { boundary } => {
                    self.ledger.lateral_inflow_m3 += q_lat[i] * dt;
                    self.ledger.outfall_outflow_m3 += q_total * dt;
                    self.node_depths_m[i] = match boundary {
                        PipeOutfallBoundary::Free => 0.0,
                        PipeOutfallBoundary::FixedStage(stage) => (stage - node.invert_m).max(0.0),
                    };
                }
                PipeNodeKind::Junction {
                    max_depth_m,
                    surcharge_depth_m,
                    shaft_area_m2,
                    ponding_area_m2,
                } => {
                    self.ledger.lateral_inflow_m3 += q_lat[i] * dt;
                    let cap = max_depth_m + surcharge_depth_m;
                    let d_old = self.node_depths_m[i];
                    let shaft = (shaft_area_m2 + surf_area[i]).max(1e-4);
                    let volume = q_total * dt;
                    let d_new = if ponding_area_m2 > 0.0 {
                        // The area changes at the rim, so a step across it is split there.
                        let ponded = ponding_area_m2 + surf_area[i];
                        let above = (d_old - cap).max(0.0) * ponded;
                        let below = (d_old.min(cap) - cap) * shaft;
                        let from_rim = above + below + volume;
                        if from_rim > 0.0 {
                            cap + from_rim / ponded
                        } else {
                            (cap + from_rim / shaft).max(0.0)
                        }
                    } else {
                        let d = (d_old + volume / shaft).max(0.0);
                        if d > cap {
                            let excess_vol = (d - cap) * shaft;
                            self.ledger.flooding_loss_m3 += excess_vol;
                            self.node_flooding_rate[i] = excess_vol / dt;
                        }
                        d.min(cap)
                    };
                    self.node_depths_m[i] = d_new;
                }
                PipeNodeKind::Storage {
                    max_depth_m,
                    area_m2,
                } => {
                    self.ledger.lateral_inflow_m3 += q_lat[i] * dt;
                    let area = (area_m2 + surf_area[i]).max(1e-4);
                    let depth = (self.node_depths_m[i] + (q_total * dt) / area).max(0.0);
                    if depth > max_depth_m {
                        let excess_vol = (depth - max_depth_m) * area;
                        self.ledger.flooding_loss_m3 += excess_vol;
                        self.node_flooding_rate[i] = excess_vol / dt;
                    }
                    self.node_depths_m[i] = depth.min(max_depth_m);
                }
            }
        }
    }
}

/// Uncommitted transactional step of a [`NativePipeNetwork`].
///
/// Call [`Self::accept`] to commit. Dropping without accepting leaves the parent network unchanged.
pub struct NativePipeTrial<'a> {
    parent: &'a mut NativePipeNetwork,
    candidate: NativePipeNetwork,
}

impl NativePipeTrial<'_> {
    /// Proposed end-of-step network state.
    pub fn state(&self) -> NativePipeState {
        self.candidate.state()
    }

    /// Commits the trial state to the parent network and returns the committed state.
    pub fn accept(self) -> NativePipeState {
        *self.parent = self.candidate;
        self.parent.state()
    }
}
