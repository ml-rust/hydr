//! Conservative water exchange between hydraulic components.

mod checkpoint;
mod links;

pub mod channel_pools;
#[doc(no_inline)]
pub use channel_pools::{
    CHANNEL_POOL_CONTRACT_VERSION, CHANNEL_POOL_SNAPSHOT_SCHEMA, ChannelPoolBatch,
    ChannelPoolConfig, ChannelPoolConnection, ChannelPoolConnectionLedger, ChannelPoolCounterData,
    ChannelPoolDonorCut, ChannelPoolEndpoint, ChannelPoolError, ChannelPoolForcingInterval,
    ChannelPoolInitialState, ChannelPoolIntervalAccountingData, ChannelPoolIntervalSnapshotData,
    ChannelPoolIterationData, ChannelPoolNativeIntervalData, ChannelPoolPreviousData,
    ChannelPoolReach, ChannelPoolReachForcing, ChannelPoolSetup, ChannelPoolSnapshot,
    ChannelPoolSnapshotData, ChannelPoolStepDiagnostics, ChannelPoolTensorForcingInterval,
    ChannelPoolTensorReachForcing, ChannelPoolTransfer, ChannelPoolTrial, ChannelPoolWaterBalance,
    channel_pool_capabilities,
};

pub mod level_pools;

#[doc(no_inline)]
pub use level_pools::CoupledPoolInflowValue;
#[doc(no_inline)]
pub use level_pools::{
    COUPLED_LEVEL_POOL_CONTRACT_VERSION, COUPLED_LEVEL_POOL_SNAPSHOT_SCHEMA, CoupledLevelPoolBatch,
    CoupledLevelPoolConfig, CoupledLevelPoolError, CoupledLevelPoolForcingInterval,
    CoupledLevelPoolInitialState, CoupledLevelPoolIterationData, CoupledLevelPoolSetup,
    CoupledLevelPoolSnapshot, CoupledLevelPoolSnapshotData, CoupledLevelPoolStartData,
    CoupledLevelPoolStepDiagnostics, CoupledLevelPoolTransfer, CoupledLevelPoolTrial,
    CoupledPoolAttachment, CoupledPoolConnection, CoupledPoolInflow, CoupledPoolInflowBinding,
    CoupledPoolInflowLedger, CoupledPoolInflowReceipt, CoupledPoolSupport,
    coupled_level_pool_capabilities,
};

pub mod river_groundwater;
#[doc(no_inline)]
pub use river_groundwater::{
    RiverAquiferCoupler, RiverAquiferLedger, RiverAquiferLink, RiverAquiferRegime,
    RiverAquiferSnapshotData, RiverAquiferTransfer, link_exchange_volume_m3,
};

pub mod runoff_pools;
#[doc(no_inline)]
pub use runoff_pools::{
    RUNOFF_POOL_CONTRACT_VERSION, RUNOFF_POOL_SNAPSHOT_SCHEMA, RunoffPoolBatch, RunoffPoolConfig,
    RunoffPoolError, RunoffPoolForcingInterval, RunoffPoolInitialState, RunoffPoolMeteorology,
    RunoffPoolOutletBinding, RunoffPoolSetup, RunoffPoolSnapshot, RunoffPoolSnapshotData,
    RunoffPoolStepDiagnostics, RunoffPoolTrial, RunoffPoolWaterBalance, runoff_pool_capabilities,
};

pub mod surface_channels;
#[doc(no_inline)]
pub use surface_channels::{
    SURFACE_CHANNEL_CONTRACT_VERSION, SURFACE_CHANNEL_PORT_WIDTH_TOLERANCE,
    SURFACE_CHANNEL_SNAPSHOT_SCHEMA, SURFACE_CHANNEL_TANGENT_TOLERANCE, StructureScenario,
    SurfaceChannelActuators, SurfaceChannelAttachment, SurfaceChannelBatch, SurfaceChannelConfig,
    SurfaceChannelControlledGates, SurfaceChannelControlledPumps, SurfaceChannelControls,
    SurfaceChannelCounterData, SurfaceChannelDefinition, SurfaceChannelError,
    SurfaceChannelForcingInterval, SurfaceChannelFreeOutlet, SurfaceChannelGeometryReceipt,
    SurfaceChannelInitialState, SurfaceChannelIntervalSnapshotData, SurfaceChannelLink,
    SurfaceChannelLinkLedger, SurfaceChannelLinkTransfer, SurfaceChannelNode,
    SurfaceChannelOperating, SurfaceChannelOperatingData, SurfaceChannelOperationOwner,
    SurfaceChannelOperationReceipt, SurfaceChannelPoolEnd, SurfaceChannelPoolEndLedger,
    SurfaceChannelPoolEndTransfer, SurfaceChannelPoolStep, SurfaceChannelPort,
    SurfaceChannelPortCounterData, SurfaceChannelPortLedger, SurfaceChannelPortRegime,
    SurfaceChannelPortTransfer, SurfaceChannelPreviousData, SurfaceChannelReach,
    SurfaceChannelReachForcing, SurfaceChannelRunoff, SurfaceChannelRunoffCounterData,
    SurfaceChannelRunoffDestination, SurfaceChannelRunoffLedger, SurfaceChannelRunoffOutlet,
    SurfaceChannelRunoffShare, SurfaceChannelRunoffTransfer, SurfaceChannelSetup,
    SurfaceChannelSetupData, SurfaceChannelSignal, SurfaceChannelSnapshot,
    SurfaceChannelSnapshotData, SurfaceChannelStepDiagnostics, SurfaceChannelStructure,
    SurfaceChannelStructureLedger, SurfaceChannelStructureTransfer, SurfaceChannelTrial,
    SurfaceChannelWaterBalance, SurfaceChannelWeirRegime, surface_channel_capabilities,
};

pub mod surface_drainage;
#[doc(no_inline)]
pub use surface_drainage::{
    DrainageControlAuthorityTable, DrainageControlClaim, SURFACE_DRAINAGE_CONTRACT_VERSION,
    SURFACE_DRAINAGE_SNAPSHOT_SCHEMA, SurfaceDrainageBatch, SurfaceDrainageConfig,
    SurfaceDrainageError, SurfaceDrainageInlet, SurfaceDrainageInletTransfer, SurfaceDrainageSetup,
    SurfaceDrainageSnapshotData, SurfaceDrainageStepDiagnostics, SurfaceDrainageTrial,
    inlet_discharge_m3_per_s, surface_drainage_capabilities,
};

pub mod surface_channel_drainage;
#[doc(no_inline)]
pub use surface_channel_drainage::{
    SURFACE_CHANNEL_DRAINAGE_CONTRACT_VERSION, SURFACE_CHANNEL_DRAINAGE_SNAPSHOT_SCHEMA,
    SurfaceChannelDrainageBatch, SurfaceChannelDrainageError, SurfaceChannelDrainageSetup,
    SurfaceChannelDrainageSnapshotData, SurfaceChannelDrainageStepDiagnostics,
    SurfaceChannelDrainageTrial, surface_channel_drainage_capabilities,
};
