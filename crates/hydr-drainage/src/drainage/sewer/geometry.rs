//! Circular gravity-pipe section properties and Manning normal depth.
//!
//! Depths below the crown use the shared [`PipeCrossSection::Circular`] free-surface geometry and
//! [`PipeCrossSection::manning_conveyance`]. At or above the crown, a gravity pipe flows full bore:
//! the area is the full circle and the hydraulic radius is exactly `D / 4`. The Preissmann slot of
//! the dynamic solver never enters these steady checks.

use super::super::native::PipeCrossSection;
use super::constants::{MAX_NORMAL_DEPTH_RATIO, STANDARD_GRAVITY_M_PER_S2};

/// Slot celerity passed to the shared section geometry (`m/s`).
///
/// Only depths strictly below the crown reach the shared geometry. There the slot width affects
/// neither area nor hydraulic radius, so the value only needs to be finite and positive.
const SLOT_CELERITY_M_PER_S: f64 = 10.0;

/// Bisection iterations for the normal depth search. `0.938 D / 2^50` is far below any survey
/// precision for practical diameters.
const NORMAL_DEPTH_ITERATIONS: usize = 50;

/// Full-bore properties of a circular pipe.
#[derive(Clone, Copy, Debug)]
pub(super) struct FullBore {
    /// Full interior area `π D² / 4` (`m²`).
    pub(super) area_m2: f64,
    /// Full-bore Manning conveyance `K = A R^(2/3) / n` with `R = D / 4` (`m³/s`).
    pub(super) conveyance_m3_per_s: f64,
}

/// Steady uniform (normal) flow state in a circular pipe.
#[derive(Clone, Copy, Debug)]
pub(super) struct NormalFlow {
    /// Normal depth, equal to the diameter when full or surcharged (`m`).
    pub(super) depth_m: f64,
    /// Mean velocity at the design flow (`m/s`).
    pub(super) velocity_m_per_s: f64,
    /// Manning conveyance at the normal depth (`m³/s`).
    pub(super) conveyance_m3_per_s: f64,
}

fn circular(diameter_m: f64) -> PipeCrossSection {
    PipeCrossSection::Circular { diameter_m }
}

/// Returns full-bore area and Manning conveyance for diameter `diameter_m` (`m`) and roughness `n`.
pub(super) fn full_bore(diameter_m: f64, manning_n: f64) -> FullBore {
    let area_m2 = circular(diameter_m).full_area_m2();
    let hydraulic_radius_m = 0.25 * diameter_m;
    FullBore {
        area_m2,
        conveyance_m3_per_s: (area_m2 / manning_n) * hydraulic_radius_m.powf(2.0 / 3.0),
    }
}

/// Returns `(flow_area_m2, hydraulic_radius_m)` at depth `depth_m` in a circular pipe.
///
/// Depths at or above the crown return the full-bore area and `R = D / 4`.
pub(super) fn circular_flow_geometry(diameter_m: f64, depth_m: f64) -> (f64, f64) {
    if depth_m <= 0.0 || diameter_m <= 0.0 {
        return (0.0, 0.0);
    }
    let section = circular(diameter_m);
    if depth_m >= diameter_m {
        return (section.full_area_m2(), 0.25 * diameter_m);
    }
    let hydraulics = section.hydraulics(depth_m, STANDARD_GRAVITY_M_PER_S2, SLOT_CELERITY_M_PER_S);
    (hydraulics.area_m2, hydraulics.hydraulic_radius_m)
}

/// Manning conveyance below the crown (`m³/s`).
fn partial_conveyance(diameter_m: f64, manning_n: f64, depth_m: f64) -> f64 {
    circular(diameter_m).manning_conveyance(
        depth_m,
        manning_n,
        STANDARD_GRAVITY_M_PER_S2,
        SLOT_CELERITY_M_PER_S,
    )
}

/// Solves the Manning normal depth for `design_flow_m3s` in a circular pipe.
///
/// Zero flow returns a dry pipe. A non-positive slope or a flow at or above the full-bore
/// capacity returns the full-bore state. Otherwise the depth is bisected on
/// `[0, MAX_NORMAL_DEPTH_RATIO * D]`.
pub(super) fn solve_circular_normal_flow(
    diameter_m: f64,
    manning_n: f64,
    slope: f64,
    design_flow_m3s: f64,
    full_capacity_m3s: f64,
    full: FullBore,
) -> NormalFlow {
    if design_flow_m3s <= 0.0 {
        return NormalFlow {
            depth_m: 0.0,
            velocity_m_per_s: 0.0,
            conveyance_m3_per_s: 0.0,
        };
    }
    if slope <= 0.0 || design_flow_m3s >= full_capacity_m3s {
        return NormalFlow {
            depth_m: diameter_m,
            velocity_m_per_s: design_flow_m3s / full.area_m2,
            conveyance_m3_per_s: full.conveyance_m3_per_s,
        };
    }

    let sqrt_slope = slope.sqrt();
    let depth_m = bisect_predicate(
        0.0,
        MAX_NORMAL_DEPTH_RATIO * diameter_m,
        NORMAL_DEPTH_ITERATIONS,
        |depth| partial_conveyance(diameter_m, manning_n, depth) * sqrt_slope < design_flow_m3s,
    );
    let (area_m2, _) = circular_flow_geometry(diameter_m, depth_m);
    let velocity_m_per_s = if area_m2 > 1e-15 {
        design_flow_m3s / area_m2
    } else {
        0.0
    };
    NormalFlow {
        depth_m,
        velocity_m_per_s,
        conveyance_m3_per_s: partial_conveyance(diameter_m, manning_n, depth_m),
    }
}

/// Bisects `[lo, hi]` for the boundary of a monotone predicate and returns the final midpoint.
///
/// `below(x)` must hold on the lower part of the interval and fail on the upper part. Each
/// iteration moves `lo` to the midpoint when `below` holds there, otherwise `hi`.
///
/// This local helper should move to `solvr::optimize::scalar::bisect_predicate` once hydr
/// depends on a solvr release that ships it.
fn bisect_predicate(
    mut lo: f64,
    mut hi: f64,
    iterations: usize,
    below: impl Fn(f64) -> bool,
) -> f64 {
    for _ in 0..iterations {
        let mid = 0.5 * (lo + hi);
        if below(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
