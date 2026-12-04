use super::baseflow::{BaseflowConfig, SubsurfaceBaseflow};
use super::coastal::CoastalForcing;
use super::definition::Definition;
use super::forcing_history::ForcingPrefix;
use super::groundwater::{GroundwaterConfig, UnconfinedAquifer};
use super::subgrid::SubgridTerrain;
use super::tensor::land::TensorLand;
use super::tensor::land_sources::checked_volume;
use super::tensor::{TensorDomain, TensorState};
use super::{
    BoundaryConditions, CONTRACT_VERSION, CellResult, EngineError, ForcingSchedule, InitialState,
    Snapshot, SolverConfig, SolverSetup, StepDiagnostics, WaterLedger,
};
use crate::model::{CellState, Domain, FlowState};
use crate::soil::{LandModel, SoilState};
use numr::dtype::DType;
use numr::ops::{
    BinaryOps, CompareOps, ConditionalOps, CorrectlyRoundedOps, HypotOps, IndexingOps, ReduceOps,
    ScalarOps, TypeConversionOps, UnaryOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use solvr::optimize::roots::{BatchedBisectionAlgorithms, BatchedNewtonAlgorithms};
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct GroundwaterPending {
    pub elapsed_s: f64,
    pub infiltration_m: Vec<f64>,
    pub pet_remaining_m: Vec<f64>,
}

#[derive(Clone)]
pub(super) struct Accepted<R: Runtime<DType = DType>> {
    pub time: f64,
    pub land: TensorLand<R>,
    pub ledger: WaterLedger,
    pub steps: usize,
    pub last: Option<super::receipts::StepReceipt<R>>,
    pub flow: TensorState<R>,
    pub baseflow_storage: Option<Arc<Vec<f64>>>,
    pub root_zone_storage: Option<Arc<Vec<f64>>>,
    pub gw_pending: Option<GroundwaterPending>,
}

/// Runtime-selected shallow-water engine with atomic accepted steps.
pub struct Solver<R: Runtime<DType = DType>> {
    pub(super) definition: Arc<Definition>,
    pub(super) accepted: Accepted<R>,
    pub(super) context: Arc<TensorDomain<R>>,
    pub(super) coastal: CoastalForcing,
    pub(super) subgrid: Option<Arc<SubgridTerrain>>,
    pub(super) baseflow: Option<Arc<SubsurfaceBaseflow>>,
    pub(super) groundwater: Option<Arc<UnconfinedAquifer>>,
}

/// A clone shares the immutable definition, domain and accepted tensors.
impl<R: Runtime<DType = DType>> Clone for Solver<R> {
    fn clone(&self) -> Self {
        Self {
            definition: Arc::clone(&self.definition),
            accepted: self.accepted.clone(),
            context: Arc::clone(&self.context),
            coastal: self.coastal,
            subgrid: self.subgrid.clone(),
            baseflow: self.baseflow.clone(),
            groundwater: self.groundwater.clone(),
        }
    }
}

impl<R: Runtime<DType = DType>> Solver<R>
where
    R::Client: BinaryOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + CorrectlyRoundedOps<R>
        + IndexingOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + UnaryOps<R>
        + TypeConversionOps<R>
        + HypotOps<R>
        + numr::ops::CumulativeOps<R>
        + numr::ops::ShapeOps<R>
        + BatchedBisectionAlgorithms<R>
        + BatchedNewtonAlgorithms<R>,
{
    /// Constructs an engine from explicit physical state and complete bounded forcing.
    ///
    /// # Errors
    /// Rejects incompatible spatial support, initial time, state, boundaries, or numerical controls.
    pub fn new(
        client: R::Client,
        setup: SolverSetup,
        initial: InitialState,
    ) -> Result<Self, EngineError> {
        Self::with_prefix(client, setup, None, initial)
    }

    /// Constructs an engine whose forcing window follows `prefix`.
    ///
    /// Device sources cover only the retained window. `None` starts an empty prefix at the first interval.
    /// With a prefix, `initial.time` can equal the window end, as a checkpoint at the forcing end does.
    pub(super) fn with_prefix(
        client: R::Client,
        setup: SolverSetup,
        prefix: Option<ForcingPrefix>,
        initial: InitialState,
    ) -> Result<Self, EngineError> {
        let SolverSetup {
            domain,
            land,
            boundaries,
            forcing,
            config,
        } = setup;
        let InitialState {
            time: initial_time,
            flow: state,
            soil,
        } = initial;
        config.check()?;
        if let Some(error) = crate::tensor::probe_f64::<R, _>(&client)? {
            return Err(EngineError::rejected(
                "arithmetic environment",
                error.message("surface"),
            ));
        }
        if let Some(error) = crate::tensor::probe_correctly_rounded::<R>() {
            return Err(EngineError::rejected(
                "arithmetic environment",
                error.message("surface"),
            ));
        }
        let state = FlowState::new(&domain, state.cells().to_vec())?;
        let boundaries =
            BoundaryConditions::with_open_faces(&domain, boundaries.open_faces().to_vec())?;
        let forcing = ForcingSchedule::new(&domain, &boundaries, forcing.intervals().to_vec())?;
        let covered = match &prefix {
            None => forcing.at(initial_time).is_some(),
            Some(_) => {
                let intervals = forcing.intervals();
                intervals
                    .first()
                    .is_some_and(|first| first.start <= initial_time)
                    && intervals
                        .last()
                        .is_some_and(|last| initial_time <= last.end)
            }
        };
        if !initial_time.is_finite() || !covered {
            return Err(EngineError::rejected(
                "initial time",
                format!("time={initial_time}: supply a finite time inside forcing coverage"),
            ));
        }
        let land = LandModel::new(&domain, land.cells().to_vec())
            .map_err(super::tensor::land::static_error)?;
        let soil = SoilState::new(&land, soil.cells().to_vec())
            .map_err(super::tensor::land::static_error)?;
        let land_state = TensorLand::new(client.clone(), &land, &soil)?;
        let prefix = match prefix {
            Some(prefix) => prefix,
            None => ForcingPrefix::empty(
                forcing
                    .intervals()
                    .first()
                    .map(|interval| interval.start)
                    .ok_or_else(|| {
                        EngineError::rejected("forcing", "no intervals: supply explicit coverage")
                    })?,
            ),
        };
        let definition = Definition::new(domain, land, boundaries, forcing, config, prefix)?;
        let context = TensorDomain::<R>::new(client, &definition.domain, &definition.forcing)?;
        let flow_state = TensorState::from_flow(context.client.device(), &state)?;
        let volume = checked_volume(
            &context.client,
            &flow_state.h,
            definition.domain.grid().cell_area(),
        )?;
        Ok(Self {
            definition: Arc::new(definition),
            accepted: Accepted {
                time: initial_time,
                land: land_state,
                ledger: WaterLedger::new(volume),
                steps: 0,
                last: None,
                flow: flow_state,
                baseflow_storage: None,
                root_zone_storage: None,
                gw_pending: None,
            },
            context: Arc::new(context),
            coastal: CoastalForcing::default(),
            subgrid: None,
            baseflow: None,
            groundwater: None,
        })
    }

    /// Attaches opt-in subgrid terrain storage-elevation and face-conveyance tables.
    ///
    /// Preserves exact finite-volume mass conservation and lake-at-rest well-balancing while
    /// resolving sub-cell river channels, levees, and partial-cell inundation on coarse grids.
    ///
    /// # Errors
    /// Rejects a subgrid terrain whose coarse grid does not match this solver's domain grid.
    pub fn with_subgrid_terrain(mut self, subgrid: SubgridTerrain) -> Result<Self, EngineError> {
        if subgrid.grid() != self.domain().grid() {
            return Err(EngineError::rejected(
                "subgrid terrain",
                format!(
                    "subgrid grid {:?} != domain grid {:?}",
                    subgrid.grid().dimensions(),
                    self.domain().grid().dimensions()
                ),
            ));
        }
        self.subgrid = Some(Arc::new(subgrid));
        Ok(self)
    }

    /// Returns the attached subgrid terrain tables, if any.
    pub fn subgrid_terrain(&self) -> Option<&SubgridTerrain> {
        self.subgrid.as_deref()
    }

    /// Attaches opt-in 2D subsurface baseflow routing and valley exfiltration.
    ///
    /// # Errors
    /// Rejects invalid baseflow parameters, mismatched mask/storage lengths, or nonfinite/negative storage.
    pub fn with_baseflow(mut self, config: BaseflowConfig) -> Result<Self, EngineError> {
        if self.groundwater.is_some() {
            return Err(EngineError::rejected(
                "baseflow",
                "groundwater aquifer already attached: attach either baseflow or groundwater",
            ));
        }
        let bf = SubsurfaceBaseflow::new(self.domain(), config)?;
        if self.accepted.baseflow_storage.is_none() {
            self.accepted.baseflow_storage = Some(Arc::new(bf.initial_storage_m().to_vec()));
        }
        self.baseflow = Some(Arc::new(bf));
        Ok(self)
    }

    /// Returns the attached subsurface baseflow model, if any.
    pub fn baseflow(&self) -> Option<&SubsurfaceBaseflow> {
        self.baseflow.as_deref()
    }

    /// Returns the accepted per-cell subsurface baseflow storage in metres, if baseflow is attached.
    pub fn baseflow_storage(&self) -> Option<&[f64]> {
        self.accepted.baseflow_storage.as_deref().map(Vec::as_slice)
    }

    /// Attaches an opt-in 2D unconfined Darcy groundwater aquifer with head-dependent surface exchange.
    ///
    /// # Errors
    /// Rejects invalid aquifer parameters, mismatched lengths, or if conceptual baseflow is already attached.
    pub fn with_groundwater(mut self, config: GroundwaterConfig) -> Result<Self, EngineError> {
        if self.baseflow.is_some() {
            return Err(EngineError::rejected(
                "groundwater",
                "baseflow reservoir already attached: attach either groundwater or baseflow",
            ));
        }
        if config.allow_losing_seepage {
            return Err(EngineError::rejected(
                "groundwater",
                "allow_losing_seepage is not yet coupled into surface withdrawal accounting; set false on Solver",
            ));
        }
        let aq = UnconfinedAquifer::new(self.domain(), config)?;
        if self.accepted.baseflow_storage.is_none() {
            self.accepted.baseflow_storage = Some(Arc::new(aq.initial_storage_m().to_vec()));
        }
        if self.accepted.root_zone_storage.is_none() {
            self.accepted.root_zone_storage =
                aq.initial_root_zone_m().map(|v| Arc::new(v.to_vec()));
        }
        self.groundwater = Some(Arc::new(aq));
        Ok(self)
    }

    /// Returns the attached unconfined Darcy groundwater aquifer, if any.
    pub fn groundwater(&self) -> Option<&UnconfinedAquifer> {
        self.groundwater.as_deref()
    }

    /// Returns accepted per-cell equivalent groundwater storage in metres, if attached.
    pub fn groundwater_storage(&self) -> Option<&[f64]> {
        self.groundwater
            .as_ref()
            .and(self.accepted.baseflow_storage.as_deref().map(Vec::as_slice))
    }

    /// Returns accepted per-cell root-zone moisture storage in metres, if configured.
    pub fn root_zone_storage(&self) -> Option<&[f64]> {
        self.groundwater.as_ref().and(
            self.accepted
                .root_zone_storage
                .as_deref()
                .map(Vec::as_slice),
        )
    }

    /// Returns accumulated per-cell infiltration (`m`) awaiting the next multirate groundwater step, if any.
    pub fn pending_groundwater_infiltration(&self) -> Option<&[f64]> {
        self.accepted
            .gw_pending
            .as_ref()
            .map(|p| p.infiltration_m.as_slice())
    }

    /// Computes accepted per-cell groundwater hydraulic head `H_g = z_bottom + S_g / S_y` in metres.
    pub fn groundwater_head(&self) -> Option<Vec<f64>> {
        let aq = self.groundwater.as_ref()?;
        let storage = self.accepted.baseflow_storage.as_deref()?;
        Some(aq.head_field(storage))
    }

    /// Computes per-cell water-surface elevation (`m`) using exact subgrid stage inversion when attached.
    pub fn water_surface_elevation(&self) -> Result<Vec<f64>, EngineError> {
        let h = self.accepted.flow.h.try_to_vec::<f64>()?;
        if let Some(sg) = &self.subgrid {
            Ok(sg.stage_field(&h))
        } else {
            Ok(self
                .domain()
                .bed()
                .iter()
                .zip(h)
                .map(|(&z, depth)| z + depth)
                .collect())
        }
    }

    /// Computes per-cell inundated area fraction in `[0.0, 1.0]` using subgrid curves when attached.
    pub fn wet_fraction(&self) -> Result<Vec<f64>, EngineError> {
        let h = self.accepted.flow.h.try_to_vec::<f64>()?;
        if let Some(sg) = &self.subgrid {
            Ok(sg.wet_fraction_field(&h))
        } else {
            Ok(h.into_iter()
                .map(|v| if v > 0.0 { 1.0 } else { 0.0 })
                .collect())
        }
    }

    /// Attaches opt-in coastal wind, Coriolis, and atmospheric pressure forcing.
    pub fn with_coastal_forcing(mut self, coastal: CoastalForcing) -> Result<Self, EngineError> {
        self.set_coastal_forcing(coastal)?;
        Ok(self)
    }

    /// Updates opt-in coastal wind, Coriolis, and atmospheric pressure forcing between intervals.
    pub fn set_coastal_forcing(&mut self, coastal: CoastalForcing) -> Result<(), EngineError> {
        coastal.validate()?;
        self.coastal = coastal;
        Ok(())
    }

    /// Returns the active coastal momentum forcing configuration.
    pub fn coastal_forcing(&self) -> CoastalForcing {
        self.coastal
    }

    /// Returns the immutable checked domain and reference metadata.
    pub fn domain(&self) -> &Domain {
        &self.definition.domain
    }

    /// Returns the explicit physical land support.
    pub fn land(&self) -> &LandModel {
        &self.definition.land
    }

    /// Projects complete accepted native soil memory.
    ///
    /// # Errors
    /// Returns runtime transfer or physical state errors.
    pub fn soil_state(&self) -> Result<SoilState, EngineError> {
        self.accepted.land.soil_state()
    }

    /// Returns the immutable numerical controls.
    pub fn config(&self) -> &SolverConfig {
        &self.definition.config
    }

    /// Returns accepted elapsed time in seconds.
    pub fn time(&self) -> f64 {
        self.accepted.time
    }

    /// Projects complete accepted depth and discharge fields.
    ///
    /// # Errors
    /// Returns runtime transfer or physical state errors.
    pub fn state(&self) -> Result<FlowState, EngineError> {
        self.accepted.flow.to_flow(self.domain())
    }

    /// Returns the component's cumulative water ledger.
    pub fn ledger(&self) -> &WaterLedger {
        &self.accepted.ledger
    }

    /// Projects the last accepted interval and detailed tensor receipts.
    ///
    /// # Errors
    /// Returns runtime transfer or receipt shape errors.
    pub fn last_step(&self) -> Result<Option<StepDiagnostics>, EngineError> {
        self.accepted
            .last
            .as_ref()
            .map(|receipt| receipt.project(&self.context, &self.accepted.land))
            .transpose()
    }

    /// Captures every continuation-relevant value without exposing mutable aliases.
    pub fn snapshot(&self) -> Snapshot<R> {
        Snapshot {
            context: Arc::clone(&self.context),
            contract: CONTRACT_VERSION,
            definition: Arc::clone(&self.definition),
            accepted: self.accepted.clone(),
        }
    }

    /// Projects one cell's accepted physical output without crossing masks or barriers.
    ///
    /// # Errors
    /// Returns runtime transfer errors.
    pub fn cell(&self, index: usize) -> Result<CellResult, EngineError> {
        if index >= self.domain().grid().cell_count() || !self.domain().active()[index] {
            return Ok(CellResult::Unsupported);
        }
        let cell = CellState {
            h: self.accepted.flow.h.narrow(0, index, 1)?.item::<f64>()?,
            qx: self.accepted.flow.qx.narrow(0, index, 1)?.item::<f64>()?,
            qy: self.accepted.flow.qy.narrow(0, index, 1)?.item::<f64>()?,
        };
        if cell.h == 0.0 {
            return Ok(CellResult::Dry);
        }
        Ok(CellResult::Wet {
            depth: cell.h,
            elevation: self.domain().bed()[index] + cell.h,
            velocity: [cell.qx / cell.h, cell.qy / cell.h],
            discharge_per_width: [cell.qx, cell.qy],
        })
    }

    /// Queries projected metre coordinates using their containing cell, with no interpolation.
    ///
    /// Internal ties select the positive-coordinate cell. Maximum exterior edges are unsupported.
    ///
    /// # Errors
    /// Returns runtime transfer errors.
    pub fn cell_at(&self, x: f64, y: f64) -> Result<CellResult, EngineError> {
        let [ox, oy] = self.domain().reference().origin();
        let (dx, dy) = self.domain().grid().spacing();
        let (nx, ny) = self.domain().grid().dimensions();
        let column = (x - ox) / dx;
        let row = (y - oy) / dy;
        if !column.is_finite()
            || !row.is_finite()
            || column < 0.0
            || row < 0.0
            || column >= nx as f64
            || row >= ny as f64
        {
            return Ok(CellResult::Unsupported);
        }
        self.cell(row.floor() as usize * nx + column.floor() as usize)
    }
}

impl<R: Runtime<DType = DType>> std::fmt::Debug for Solver<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Solver")
            .field("runtime", &R::name())
            .field("time", &self.accepted.time)
            .field("steps", &self.accepted.steps)
            .finish_non_exhaustive()
    }
}
