//! Safe Rust interface over the pinned EPA SWMM v5.2.4 drainage worker.
//!
//! Each [`drainage::SwmmDrainage`] instance runs an isolated worker process so SWMM's
//! process-global C state never aliases across instances and the workspace keeps
//! `#![forbid(unsafe_code)]`.
//!
//! # Features
//!
//! - `rayon` (default): parallel CPU execution through `hydr-core`.
//! - `cuda`: CUDA backend through `hydr-core`.
//! - `wgpu`: WebGPU backend through `hydr-core`.
//! - `serde`: `Serialize` and `Deserialize` for the public [`drainage::sewer`] network, rule,
//!   report, design code, and pumping types. Enums with named fields use an internal tag
//!   (`formula`, `material`, or `kind`) with `snake_case` variant names. `SewerError` is excluded.

pub mod drainage;
