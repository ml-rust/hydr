//! Typed errors for steady-state sewer design checks.

use std::fmt;

use super::super::DrainageError;

/// Error returned by gravity pipe network, sanitary sewer, or pumping station checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SewerError {
    /// Manhole or pipe data, identifiers, references, or flow topology are invalid.
    InvalidNetwork(String),
    /// Outfall tailwater elevation is not finite.
    InvalidBoundary(String),
    /// Check rule, design code, flow configuration, or peak flow formula bounds are invalid.
    InvalidRules(String),
    /// Pipe material roughness coefficients or label are invalid.
    InvalidMaterial(String),
    /// Manhole inflow load is invalid or references an unknown manhole.
    InvalidInflow(String),
    /// Pumping station or rising main specification is invalid.
    InvalidPumpingStation(String),
}

impl fmt::Display for SewerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidNetwork(msg) => write!(f, "invalid sewer network: {msg}"),
            Self::InvalidBoundary(msg) => write!(f, "invalid sewer boundary: {msg}"),
            Self::InvalidRules(msg) => write!(f, "invalid sewer design rules: {msg}"),
            Self::InvalidMaterial(msg) => write!(f, "invalid sewer pipe material: {msg}"),
            Self::InvalidInflow(msg) => write!(f, "invalid sewer inflow: {msg}"),
            Self::InvalidPumpingStation(msg) => write!(f, "invalid pumping station: {msg}"),
        }
    }
}

impl std::error::Error for SewerError {}

impl From<SewerError> for DrainageError {
    fn from(error: SewerError) -> Self {
        Self::input(error.to_string())
    }
}
