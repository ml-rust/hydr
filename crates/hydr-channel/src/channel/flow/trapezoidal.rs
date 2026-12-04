//! Well-balanced HLL 1D Saint-Venant flux and wave speeds for symmetric trapezoidal channels.
//!
//! For each cell with bottom width `b > 0` and bank side slope `z = H / V >= 0`:
//! - top width: `T(h) = b + 2 z h`
//! - flow area: `A(h) = (b + z h) h`
//! - hydrostatic pressure force: `I_1(b, z, h) = g (b h^2 / 2 + z h^3 / 3)`
//! - gravity wave celerity: `c(b, z, h) = sqrt(g A(h) / T(h))`
//!
//! Uses Audusse hydrostatic bed reconstruction at every face so lake-at-rest over arbitrary
//! variable beds is preserved to machine precision, and reduces identically to rectangular flow
//! when `z == 0`.

use super::{
    ChannelError, ChannelTensorBoundary,
    admission::Fields,
    boundary::{EndpointInterior, assembly::numerical_range},
    cfl_fronts::{DryFronts, SideFronts, side_fronts},
    cfl_speeds::{CflSpeeds, FaceSpeeds},
    context::Context,
    flux::Flux,
    geometry::TrapezoidalGeometry,
};
use numr::dtype::DType;
use numr::ops::{
    BinaryOps, CompareOps, ConditionalOps, MidpointOps, NextRepresentableOps, ReduceOps, ScalarOps,
    ShapeOps, TensorOps, TwoSumOps, UnaryOps,
};
use numr::runtime::Runtime;
use numr::tensor::Tensor;
use solvr::optimize::roots::BatchedBisectionAlgorithms;

struct TrapFaceStates<R: Runtime<DType = DType>> {
    left_depth: Tensor<R>,
    right_depth: Tensor<R>,
    left_h: Tensor<R>,
    right_h: Tensor<R>,
    left_u: Tensor<R>,
    right_u: Tensor<R>,
    left_b: Tensor<R>,
    right_b: Tensor<R>,
    left_z: Tensor<R>,
    right_z: Tensor<R>,
}

fn check_trapezoidal_endpoints<R: Runtime<DType = DType>>(
    left: &ChannelTensorBoundary<R>,
    right: &ChannelTensorBoundary<R>,
    count: usize,
) -> Result<(), ChannelError> {
    for (endpoint, boundary) in [(0usize, left), (count - 1, right)] {
        if matches!(
            boundary,
            ChannelTensorBoundary::Stage { .. }
                | ChannelTensorBoundary::Discharge { .. }
                | ChannelTensorBoundary::QuiescentReservoir { .. }
        ) {
            return Err(ChannelError::input(
                "trapezoidal channel endpoints support Wall, Exterior, and FluxPort only: Stage, Discharge, and QuiescentReservoir are unsupported for trapezoidal geometry",
            )
            .at(endpoint));
        }
    }
    Ok(())
}

impl<R: Runtime<DType = DType>> Context<R>
where
    R::Client: BinaryOps<R> + CompareOps<R> + ConditionalOps<R> + ScalarOps<R> + UnaryOps<R>,
{
    fn trap_area(
        &self,
        b: &Tensor<R>,
        z: &Tensor<R>,
        h: &Tensor<R>,
    ) -> Result<Tensor<R>, ChannelError> {
        let c = &self.client;
        let zh = c.mul(z, h)?;
        let mean_w = c.add(b, &zh)?;
        Ok(c.mul(&mean_w, h)?)
    }

    fn trap_pressure(
        &self,
        b: &Tensor<R>,
        z: &Tensor<R>,
        h: &Tensor<R>,
    ) -> Result<Tensor<R>, ChannelError> {
        let c = &self.client;
        let h2 = c.mul(h, h)?;
        let h3 = c.mul(&h2, h)?;
        let rect_term = c.mul_scalar(&c.mul(b, &h2)?, 0.5)?;
        let bank_term = c.mul_scalar(&c.mul(z, &h3)?, 1.0 / 3.0)?;
        let sum = c.add(&rect_term, &bank_term)?;
        Ok(c.mul_scalar(&sum, self.definition.config.gravity)?)
    }

    pub(in crate::channel::flow) fn trap_celerity(
        &self,
        b: &Tensor<R>,
        z: &Tensor<R>,
        h: &Tensor<R>,
    ) -> Result<Tensor<R>, ChannelError> {
        let c = &self.client;
        let area = self.trap_area(b, z, h)?;
        let two_zh = c.mul_scalar(&c.mul(z, h)?, 2.0)?;
        let top_w = c.add(b, &two_zh)?;
        let hyd_depth = c.div(&area, &top_w)?;
        Ok(c.sqrt(&c.mul_scalar(&hyd_depth, self.definition.config.gravity)?)?)
    }

    /// Exact trapezoidal dry-bed rarefaction speed `phi(h) = \int_0^h sqrt(g T(s) / A(s)) ds`.
    ///
    /// Substituting `s = h t^2` removes the integrable `1 / sqrt(s)` singularity at `s = 0`:
    /// `phi(h) = 2 sqrt(g h) \int_0^1 sqrt((b + 2 z h t^2) / (b + z h t^2)) dt`,
    /// integrated with 8-point Gauss-Legendre quadrature on `[0, 1]`. Matches `2 c` for `z = 0`
    /// and approaches `4 c` as `b -> 0`.
    fn trap_dry_rarefaction_speed(
        &self,
        b: &Tensor<R>,
        z: &Tensor<R>,
        h: &Tensor<R>,
    ) -> Result<Tensor<R>, ChannelError> {
        const GL8_T: [f64; 8] = [
            0.019855071751231884,
            0.10166676129318664,
            0.2372337950418355,
            0.4082826787521751,
            0.591717321247825,
            0.7627662049581645,
            0.8983332387068134,
            0.9801449282487681,
        ];
        const GL8_W: [f64; 8] = [
            0.05061426814518813,
            0.11119051722668724,
            0.15685332293894363,
            0.181341891689181,
            0.181341891689181,
            0.15685332293894363,
            0.11119051722668724,
            0.05061426814518813,
        ];
        let c = &self.client;
        let zero = self.constant(h, 0.0)?;
        let one = self.constant(h, 1.0)?;
        let zh = c.mul(z, h)?;
        let mut integral = zero.clone();
        for (&t, &w) in GL8_T.iter().zip(GL8_W.iter()) {
            let t2 = t * t;
            let zh_t2 = c.mul_scalar(&zh, t2)?;
            let two_zh_t2 = c.mul_scalar(&zh, 2.0 * t2)?;
            let num = c.add(b, &two_zh_t2)?;
            let den = c.add(b, &zh_t2)?;
            let safe_den = c.where_cond(&c.gt(&den, &zero)?, &den, &one)?;
            let term = c.mul_scalar(&c.sqrt(&c.div(&num, &safe_den)?)?, w)?;
            integral = c.add(&integral, &term)?;
        }
        let two_sqrt_gh = c.mul_scalar(
            &c.sqrt(&c.mul_scalar(h, self.definition.config.gravity)?)?,
            2.0,
        )?;
        Ok(c.mul(&two_sqrt_gh, &integral)?)
    }
}

impl<R: Runtime<DType = DType>> Context<R>
where
    R::Client: BinaryOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + MidpointOps<R>
        + NextRepresentableOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + ShapeOps<R>
        + TensorOps<R>
        + TwoSumOps<R>
        + UnaryOps<R>
        + BatchedBisectionAlgorithms<R>,
{
    fn trap_reconstruct(
        &self,
        geometry: &TrapezoidalGeometry<R>,
        fields: &Fields<R>,
        left_boundary: &ChannelTensorBoundary<R>,
        right_boundary: &ChannelTensorBoundary<R>,
    ) -> Result<TrapFaceStates<R>, ChannelError> {
        let c = &self.client;
        let count = self.count();
        let left_h_ext = self.exterior(&fields.depth, left_boundary, 0, false)?;
        let right_h_ext = self.exterior(&fields.depth, right_boundary, count - 1, false)?;
        let left_u_ext = self.exterior(&fields.velocity, left_boundary, 0, true)?;
        let right_u_ext = self.exterior(&fields.velocity, right_boundary, count - 1, true)?;
        let left_depth = c.cat(&[&left_h_ext, &fields.depth], 0)?;
        let right_depth = c.cat(&[&fields.depth, &right_h_ext], 0)?;
        let left_u = c.cat(&[&left_u_ext, &fields.velocity], 0)?;
        let right_u = c.cat(&[&fields.velocity, &right_u_ext], 0)?;
        let left_bed = c.cat(&[&self.bed.narrow(0, 0, 1)?, &self.bed], 0)?;
        let right_bed = c.cat(&[&self.bed, &self.bed.narrow(0, count - 1, 1)?], 0)?;
        let b = &geometry.bottom_width;
        let z = &geometry.side_slope;
        let left_b = c.cat(&[&b.narrow(0, 0, 1)?, b], 0)?;
        let right_b = c.cat(&[b, &b.narrow(0, count - 1, 1)?], 0)?;
        let left_z = c.cat(&[&z.narrow(0, 0, 1)?, z], 0)?;
        let right_z = c.cat(&[z, &z.narrow(0, count - 1, 1)?], 0)?;

        let common_bed = c.maximum(&left_bed, &right_bed)?;
        let zero = self.constant(&left_depth, 0.0)?;
        let left_step = c.sub(&common_bed, &left_bed)?;
        let right_step = c.sub(&common_bed, &right_bed)?;
        let left_h = c.maximum(&c.sub(&left_depth, &left_step)?, &zero)?;
        let right_h = c.maximum(&c.sub(&right_depth, &right_step)?, &zero)?;
        self.finite(&left_h, "trapezoidal left reconstructed depth")?;
        self.finite(&right_h, "trapezoidal right reconstructed depth")?;

        Ok(TrapFaceStates {
            left_depth,
            right_depth,
            left_h,
            right_h,
            left_u,
            right_u,
            left_b,
            right_b,
            left_z,
            right_z,
        })
    }

    fn trap_wave_bounds_slice(
        &self,
        fb: &Tensor<R>,
        fz: &Tensor<R>,
        left_h: &Tensor<R>,
        right_h: &Tensor<R>,
        left_u: &Tensor<R>,
        right_u: &Tensor<R>,
    ) -> Result<(Tensor<R>, Tensor<R>), ChannelError> {
        let c = &self.client;
        let zero = self.constant(left_h, 0.0)?;
        let one = self.constant(left_h, 1.0)?;
        let c_l = self.trap_celerity(fb, fz, left_h)?;
        let c_r = self.trap_celerity(fb, fz, right_h)?;
        let wet_l = c.gt(left_h, &zero)?;
        let wet_r = c.gt(right_h, &zero)?;
        let u_l = c.where_cond(&wet_l, left_u, &zero)?;
        let u_r = c.where_cond(&wet_r, right_u, &zero)?;

        let s_l_l = c.sub(&u_l, &c_l)?;
        let s_l_r = c.sub(&u_r, &c_r)?;
        let s_r_l = c.add(&u_l, &c_l)?;
        let s_r_r = c.add(&u_r, &c_r)?;

        // Exact trapezoidal dry-bed rarefaction wave speed: u_wet +/- phi(h_wet).
        let phi_l = self.trap_dry_rarefaction_speed(fb, fz, left_h)?;
        let phi_r = self.trap_dry_rarefaction_speed(fb, fz, right_h)?;
        let dry_l = c.sub(&u_r, &phi_r)?;
        let dry_r = c.add(&u_l, &phi_l)?;
        let both_wet = c.mul(&wet_l, &wet_r)?;

        // Exact trapezoidal Roe averages: u_roe weighted by sqrt(A), c_roe^2 = Delta I_1 / Delta A.
        let a_l = self.trap_area(fb, fz, left_h)?;
        let a_r = self.trap_area(fb, fz, right_h)?;
        let sqrt_al = c.sqrt(&a_l)?;
        let sqrt_ar = c.sqrt(&a_r)?;
        let sum_sqrt = c.add(&sqrt_al, &sqrt_ar)?;
        let safe_sum = c.where_cond(&both_wet, &sum_sqrt, &one)?;
        let u_roe = c.div(
            &c.add(&c.mul(&sqrt_al, &u_l)?, &c.mul(&sqrt_ar, &u_r)?)?,
            &safe_sum,
        )?;
        let h_sum = c.add(left_h, right_h)?;
        let rect_num = c.mul_scalar(&c.mul(fb, &h_sum)?, 0.5)?;
        let h_quad = c.add(
            &c.add(&c.mul(left_h, left_h)?, &c.mul(left_h, right_h)?)?,
            &c.mul(right_h, right_h)?,
        )?;
        let bank_num = c.mul_scalar(&c.mul(fz, &h_quad)?, 1.0 / 3.0)?;
        let num = c.mul_scalar(
            &c.add(&rect_num, &bank_num)?,
            self.definition.config.gravity,
        )?;
        let den = c.add(fb, &c.mul(fz, &h_sum)?)?;
        let c_roe = c.sqrt(&c.div(&num, &den)?)?;

        let lower_wet = c.minimum(&c.minimum(&s_l_l, &s_l_r)?, &c.sub(&u_roe, &c_roe)?)?;
        let upper_wet = c.maximum(&c.maximum(&s_r_l, &s_r_r)?, &c.add(&u_roe, &c_roe)?)?;
        let lower_one = c.where_cond(&wet_l, &s_l_l, &c.where_cond(&wet_r, &dry_l, &zero)?)?;
        let upper_one = c.where_cond(&wet_r, &s_r_r, &c.where_cond(&wet_l, &dry_r, &zero)?)?;
        let lower = c.where_cond(&both_wet, &lower_wet, &lower_one)?;
        let upper = c.where_cond(&both_wet, &upper_wet, &upper_one)?;
        Ok((lower, upper))
    }

    fn trap_dry_fronts(
        &self,
        geometry: &TrapezoidalGeometry<R>,
        faces: &TrapFaceStates<R>,
        frame: Option<&super::boundary::DirectBoundaryFrame<R>>,
    ) -> Result<Option<DryFronts<R>>, ChannelError> {
        let c = &self.client;
        let side = |h: &Tensor<R>, u: &Tensor<R>| -> Result<SideFronts<R>, ChannelError> {
            let zero = self.constant(h, 0.0)?;
            let wet = c.gt(h, &zero)?;
            let u_safe = c.where_cond(&wet, u, &zero)?;
            let phi = self.trap_dry_rarefaction_speed(
                &geometry.face_bottom_width,
                &geometry.face_side_slope,
                h,
            )?;
            let lower = c.sub(&u_safe, &phi)?;
            let upper = c.add(&u_safe, &phi)?;
            side_fronts(c, &lower, &upper, &wet)
        };
        let trace = |_: &Tensor<R>, _: &Tensor<R>, _: &Tensor<R>| {
            Err(ChannelError::numerical(
                "trapezoidal scalar endpoint traces are unsupported",
            ))
        };
        self.dry_fronts(
            side(&faces.left_h, &faces.left_u)?,
            side(&faces.right_h, &faces.right_u)?,
            frame,
            &trace,
        )
    }

    pub(super) fn trapezoidal_speed(
        &self,
        geometry: &TrapezoidalGeometry<R>,
        fields: &Fields<R>,
        left_boundary: &ChannelTensorBoundary<R>,
        right_boundary: &ChannelTensorBoundary<R>,
    ) -> Result<CflSpeeds<R>, ChannelError> {
        let count = self.count();
        check_trapezoidal_endpoints(left_boundary, right_boundary, count)?;
        let faces = self.trap_reconstruct(geometry, fields, left_boundary, right_boundary)?;
        let frame = self.direct_frame(left_boundary, right_boundary, || Ok(None))?;
        let fronts = self.trap_dry_fronts(geometry, &faces, frame.as_ref())?;
        let (start, len) = numerical_range(count, left_boundary, right_boundary);
        let numerical = if len > 0 {
            let (lower, upper) = self.trap_wave_bounds_slice(
                &geometry.face_bottom_width.narrow(0, start, len)?,
                &geometry.face_side_slope.narrow(0, start, len)?,
                &faces.left_h.narrow(0, start, len)?,
                &faces.right_h.narrow(0, start, len)?,
                &faces.left_u.narrow(0, start, len)?,
                &faces.right_u.narrow(0, start, len)?,
            )?;
            Some(self.directional_speeds(&lower, &upper)?)
        } else {
            None
        };
        let outer: FaceSpeeds<R> = self.assemble_face_speeds(frame.as_ref(), numerical.as_ref())?;
        Ok(CflSpeeds {
            outer,
            internal: None,
            fronts,
        })
    }

    pub(super) fn trapezoidal_flux(
        &self,
        geometry: &TrapezoidalGeometry<R>,
        fields: &Fields<R>,
        left_boundary: &ChannelTensorBoundary<R>,
        right_boundary: &ChannelTensorBoundary<R>,
    ) -> Result<Flux<R>, ChannelError> {
        let c = &self.client;
        let count = self.count();
        check_trapezoidal_endpoints(left_boundary, right_boundary, count)?;
        let faces = self.trap_reconstruct(geometry, fields, left_boundary, right_boundary)?;
        let interior = EndpointInterior {
            area: self.endpoint_pair(&fields.area, &fields.area)?,
            discharge: self.endpoint_pair(&fields.discharge, &fields.discharge)?,
            depth: self.endpoint_pair(&faces.right_h, &faces.left_h)?,
            velocity: self.endpoint_pair(&fields.velocity, &fields.velocity)?,
        };
        self.check_flux_ports(fields, &interior, left_boundary, right_boundary)?;
        let frame = self.direct_frame(left_boundary, right_boundary, || Ok(None))?;
        let fb = &geometry.face_bottom_width;
        let fz = &geometry.face_side_slope;
        let (start, len) = numerical_range(count, left_boundary, right_boundary);
        let numerical = if len > 0 {
            let n_fb = fb.narrow(0, start, len)?;
            let n_fz = fz.narrow(0, start, len)?;
            let n_lh = faces.left_h.narrow(0, start, len)?;
            let n_rh = faces.right_h.narrow(0, start, len)?;
            let n_lu = faces.left_u.narrow(0, start, len)?;
            let n_ru = faces.right_u.narrow(0, start, len)?;
            let (lower, upper) =
                self.trap_wave_bounds_slice(&n_fb, &n_fz, &n_lh, &n_rh, &n_lu, &n_ru)?;
            let speed = self.directional_speeds(&lower, &upper)?;

            let zero = self.constant(&n_lh, 0.0)?;
            let one = self.constant(&n_lh, 1.0)?;
            let wet_l = c.gt(&n_lh, &zero)?;
            let wet_r = c.gt(&n_rh, &zero)?;
            let u_l = c.where_cond(&wet_l, &n_lu, &zero)?;
            let u_r = c.where_cond(&wet_r, &n_ru, &zero)?;

            let a_l = self.trap_area(&n_fb, &n_fz, &n_lh)?;
            let a_r = self.trap_area(&n_fb, &n_fz, &n_rh)?;
            let q_l = c.mul(&a_l, &u_l)?;
            let q_r = c.mul(&a_r, &u_r)?;
            let p_l_face = self.trap_pressure(&n_fb, &n_fz, &n_lh)?;
            let p_r_face = self.trap_pressure(&n_fb, &n_fz, &n_rh)?;
            let fq_l = c.add(&c.mul(&q_l, &u_l)?, &p_l_face)?;
            let fq_r = c.add(&c.mul(&q_r, &u_r)?, &p_r_face)?;

            // Exact HLL numerical flux on conserved trapezoidal (A, Q)
            let diff_s = c.sub(&upper, &lower)?;
            let pos_span = c.gt(&diff_s, &zero)?;
            let safe_span = c.where_cond(&pos_span, &diff_s, &one)?;
            let sl_sr = c.mul(&lower, &upper)?;

            let hll_a = c.div(
                &c.add(
                    &c.sub(&c.mul(&upper, &q_l)?, &c.mul(&lower, &q_r)?)?,
                    &c.mul(&sl_sr, &c.sub(&a_r, &a_l)?)?,
                )?,
                &safe_span,
            )?;
            let hll_q = c.div(
                &c.add(
                    &c.sub(&c.mul(&upper, &fq_l)?, &c.mul(&lower, &fq_r)?)?,
                    &c.mul(&sl_sr, &c.sub(&q_r, &q_l)?)?,
                )?,
                &safe_span,
            )?;

            let ge_zero = c.ge(&lower, &zero)?;
            let le_zero = c.le(&upper, &zero)?;
            let water_mid = c.where_cond(&le_zero, &q_r, &hll_a)?;
            let water = c.where_cond(&ge_zero, &q_l, &water_mid)?;
            let mom_mid = c.where_cond(&le_zero, &fq_r, &hll_q)?;
            let momentum = c.where_cond(&ge_zero, &fq_l, &mom_mid)?;
            Some((water, momentum, speed))
        } else {
            None
        };

        let water = self.assemble_boundary_faces(
            frame.as_ref(),
            numerical.as_ref().map(|(w, _, _)| w),
            frame.as_ref().map(|f| &f.longitudinal_water),
        )?;
        let momentum = self.assemble_boundary_faces(
            frame.as_ref(),
            numerical.as_ref().map(|(_, m, _)| m),
            frame.as_ref().map(|f| &f.momentum_flux_m4_per_s2),
        )?;
        let speed =
            self.assemble_face_speeds(frame.as_ref(), numerical.as_ref().map(|(_, _, s)| s))?;
        let dry_fronts = self.trap_dry_fronts(geometry, &faces, frame.as_ref())?;
        let prescribed_water = self.prescribed_water_mask(
            frame.as_ref(),
            numerical.as_ref().map(|(w, _, _)| w),
            left_boundary,
            right_boundary,
        )?;

        // Enforce exact zero water flux at wall boundaries with device-resident slice assembly.
        let left_wall = matches!(left_boundary, ChannelTensorBoundary::Wall);
        let right_wall = matches!(right_boundary, ChannelTensorBoundary::Wall);
        let water = if left_wall || right_wall {
            let zero_face = self.constant(&water.narrow(0, 0, 1)?, 0.0)?;
            let mut pieces = Vec::with_capacity(3);
            if left_wall {
                pieces.push(zero_face.clone());
            } else {
                pieces.push(water.narrow(0, 0, 1)?);
            }
            if count > 1 {
                pieces.push(water.narrow(0, 1, count - 1)?);
            }
            if right_wall {
                pieces.push(zero_face);
            } else {
                pieces.push(water.narrow(0, count, 1)?);
            }
            let refs: Vec<_> = pieces.iter().collect();
            c.cat(&refs, 0)?
        } else {
            water
        };

        // Well-balanced hydrostatic pressure corrections: I_1(cell) - I_1(reconstructed face)
        let p_l_rec = self.trap_pressure(fb, fz, &faces.left_h)?;
        let p_r_rec = self.trap_pressure(fb, fz, &faces.right_h)?;
        let p_l_orig = self.trap_pressure(&faces.left_b, &faces.left_z, &faces.left_depth)?;
        let p_r_orig = self.trap_pressure(&faces.right_b, &faces.right_z, &faces.right_depth)?;
        let left_pressure = c.sub(&p_l_orig, &p_l_rec)?;
        let right_pressure = c.sub(&p_r_orig, &p_r_rec)?;

        for (value, name) in [
            (&water, "trapezoidal water flux"),
            (&momentum, "trapezoidal momentum flux"),
            (&left_pressure, "trapezoidal left pressure correction"),
            (&right_pressure, "trapezoidal right pressure correction"),
        ] {
            self.finite(value, name)?;
        }

        let zero_bound = self.constant(&water, 0.0)?;
        Ok(Flux {
            boundary_traces: None,
            surveyed: None,
            prescribed_water,
            water,
            water_bound: zero_bound.clone(),
            riemann: None,
            momentum,
            left_pressure,
            right_pressure,
            left_reconstructed_pressure: p_l_rec,
            right_reconstructed_pressure: p_r_rec,
            momentum_bound: zero_bound.clone(),
            left_pressure_bound: zero_bound.clone(),
            right_pressure_bound: zero_bound.clone(),
            left_reconstructed_pressure_bound: zero_bound.clone(),
            right_reconstructed_pressure_bound: zero_bound,
            speed,
            internal_speed: None,
            dry_fronts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::geometry::TensorGeometry;
    use super::super::{ChannelError, ChannelTensorBoundary};
    use crate::channel::{
        ChannelBoundary, ChannelConfig, ChannelFluxPort, ChannelForcingInterval, ChannelGeometry,
        ChannelInitialState, ChannelReach, ChannelReachDefinition, RectangularChannelCell,
        TrapezoidalChannelCell,
    };
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime, ParallelismConfig};

    type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

    fn cpu_client() -> CpuClient {
        CpuClient::new(CpuDevice::new()).with_parallelism(ParallelismConfig::new(Some(1), None))
    }

    fn trap_cell(
        id: &str,
        length_m: f64,
        bottom_width_m: f64,
        side_slope_h_per_v: f64,
        bed_elevation_m: f64,
        manning_n: f64,
    ) -> TrapezoidalChannelCell {
        TrapezoidalChannelCell {
            id: id.into(),
            length_m,
            bottom_width_m,
            side_slope_h_per_v,
            bed_elevation_m,
            maximum_depth_m: 10.0,
            manning_n,
        }
    }

    #[test]
    fn trapezoidal_lake_at_rest_over_variable_bed_is_exact() -> TestResult {
        let beds = [0.0, 0.35, 0.85, 0.5, 0.2, 0.0, 0.45, 0.1];
        let eta = 3.0;
        let b = 10.0;
        let z = 2.0;
        let dx = 100.0;
        let cells: Vec<_> = beds
            .iter()
            .enumerate()
            .map(|(i, &bed)| trap_cell(&format!("c{i}"), dx, b, z, bed, 0.03))
            .collect();
        let volumes: Vec<_> = beds
            .iter()
            .map(|&bed| {
                let h = eta - bed;
                (b + z * h) * h * dx
            })
            .collect();
        let def = ChannelReachDefinition {
            vertical_datum: "MSL".into(),
            provenance: "analytical-lake-at-rest".into(),
            geometry: ChannelGeometry::Trapezoidal { cells },
            lateral_bindings: vec![],
            config: ChannelConfig::default(),
        };
        let init = ChannelInitialState {
            time_s: 0.0,
            volume_m3: volumes,
            longitudinal_momentum_m4_per_s: vec![0.0; beds.len()],
        };
        let mut reach = ChannelReach::<CpuRuntime>::new(cpu_client(), def, init)?;
        while reach.time() < 120.0 - 1e-9 {
            let forcing = ChannelForcingInterval {
                start_s: reach.time(),
                end_s: 120.0,
                left: ChannelBoundary::Wall,
                right: ChannelBoundary::Wall,
                lateral_inputs: vec![],
            };
            reach = reach.step(120.0, &forcing)?.next;
        }
        let state = reach.state()?;
        for (i, cell) in state.iter().enumerate() {
            let stage = beds[i] + cell.depth_m;
            assert!(
                (stage - eta).abs() < 1e-11,
                "cell {i} stage drift: got {stage}, expected {eta}"
            );
            let vel = cell
                .velocity_m_per_s
                .ok_or_else(|| format!("cell {i} expected wet velocity"))?;
            assert!(vel.abs() < 1e-11, "cell {i} spurious velocity: {vel}");
        }
        Ok(())
    }

    #[test]
    fn trapezoidal_uniform_manning_normal_depth_benchmark() -> TestResult {
        let n_cells = 24usize;
        let dx: f64 = 25.0;
        let s0: f64 = 0.001;
        let b: f64 = 12.0;
        let z: f64 = 2.0;
        let n_manning: f64 = 0.03;
        let h_n: f64 = 2.5;
        let a_n: f64 = (b + z * h_n) * h_n;
        let p_n: f64 = b + 2.0 * h_n * (1.0_f64 + z * z).sqrt();
        let r_n: f64 = a_n / p_n;
        let u_n: f64 = (1.0 / n_manning) * r_n.powf(2.0 / 3.0) * s0.sqrt();
        let q_n: f64 = a_n * u_n;

        let cells: Vec<_> = (0..n_cells)
            .map(|i| {
                trap_cell(
                    &format!("c{i}"),
                    dx,
                    b,
                    z,
                    (n_cells - 1 - i) as f64 * dx * s0,
                    n_manning,
                )
            })
            .collect();
        let def = ChannelReachDefinition {
            vertical_datum: "MSL".into(),
            provenance: "analytical-manning-trapezoidal".into(),
            geometry: ChannelGeometry::Trapezoidal { cells },
            lateral_bindings: vec![],
            config: ChannelConfig::default(),
        };
        let init = ChannelInitialState {
            time_s: 0.0,
            volume_m3: vec![a_n * dx; n_cells],
            longitudinal_momentum_m4_per_s: vec![q_n * dx; n_cells],
        };
        let mut reach = ChannelReach::<CpuRuntime>::new(cpu_client(), def, init)?;
        while reach.time() < 300.0 - 1e-9 {
            let forcing = ChannelForcingInterval {
                start_s: reach.time(),
                end_s: 300.0,
                left: ChannelBoundary::Exterior {
                    depth_m: h_n,
                    velocity_m_per_s: u_n,
                },
                right: ChannelBoundary::Exterior {
                    depth_m: h_n,
                    velocity_m_per_s: u_n,
                },
                lateral_inputs: vec![],
            };
            reach = reach.step(300.0, &forcing)?.next;
        }
        let state = reach.state()?;
        let mid = &state[n_cells / 2];
        assert!(
            (mid.depth_m - h_n).abs() / h_n < 0.015,
            "normal depth mismatch: got {}, expected {}",
            mid.depth_m,
            h_n
        );
        let mid_u = mid
            .velocity_m_per_s
            .ok_or("mid reach cell expected wet velocity")?;
        assert!(
            (mid_u - u_n).abs() / u_n < 0.02,
            "normal velocity mismatch: got {mid_u}, expected {u_n}"
        );
        Ok(())
    }

    #[test]
    fn trapezoidal_zero_slope_matches_rectangular_channel() -> TestResult {
        let n_cells = 8usize;
        let dx: f64 = 100.0;
        let w: f64 = 15.0;
        let depths = [3.0_f64, 3.0, 3.0, 3.0, 1.5, 1.5, 1.5, 1.5];

        let rect_def = ChannelReachDefinition {
            vertical_datum: "MSL".into(),
            provenance: "rect-equiv".into(),
            geometry: ChannelGeometry::Rectangular {
                cells: (0..n_cells)
                    .map(|i| RectangularChannelCell {
                        id: format!("c{i}"),
                        length_m: dx,
                        width_m: w,
                        bed_elevation_m: 0.0,
                        maximum_depth_m: 10.0,
                        manning_n: 0.025,
                    })
                    .collect(),
            },
            lateral_bindings: vec![],
            config: ChannelConfig::default(),
        };
        let trap_def = ChannelReachDefinition {
            vertical_datum: "MSL".into(),
            provenance: "trap-equiv".into(),
            geometry: ChannelGeometry::Trapezoidal {
                cells: (0..n_cells)
                    .map(|i| trap_cell(&format!("c{i}"), dx, w, 0.0, 0.0, 0.025))
                    .collect(),
            },
            lateral_bindings: vec![],
            config: ChannelConfig::default(),
        };
        let init = ChannelInitialState {
            time_s: 0.0,
            volume_m3: depths.iter().map(|&h| h * w * dx).collect(),
            longitudinal_momentum_m4_per_s: vec![0.0; n_cells],
        };
        let mut rect = ChannelReach::<CpuRuntime>::new(cpu_client(), rect_def, init.clone())?;
        let mut trap = ChannelReach::<CpuRuntime>::new(cpu_client(), trap_def, init)?;
        while rect.time() < 40.0 - 1e-9 {
            let forcing = ChannelForcingInterval {
                start_s: rect.time(),
                end_s: 40.0,
                left: ChannelBoundary::Wall,
                right: ChannelBoundary::Wall,
                lateral_inputs: vec![],
            };
            rect = rect.step(40.0, &forcing)?.next;
        }
        while trap.time() < 40.0 - 1e-9 {
            let forcing = ChannelForcingInterval {
                start_s: trap.time(),
                end_s: 40.0,
                left: ChannelBoundary::Wall,
                right: ChannelBoundary::Wall,
                lateral_inputs: vec![],
            };
            trap = trap.step(40.0, &forcing)?.next;
        }
        let rs = rect.state()?;
        let ts = trap.state()?;
        let init_vol: f64 = depths.iter().map(|&h| h * w * dx).sum();
        let trap_vol: f64 = ts.iter().map(|c| c.depth_m * w * dx).sum();
        assert!(
            (trap_vol - init_vol).abs() / init_vol < 1e-12,
            "mass conservation drift: init={init_vol} trap={trap_vol}"
        );
        for i in 0..n_cells {
            assert!(
                (rs[i].depth_m - ts[i].depth_m).abs() < 1e-2,
                "cell {i} depth diff: rect={} trap={}",
                rs[i].depth_m,
                ts[i].depth_m
            );
            let ru = rs[i]
                .velocity_m_per_s
                .ok_or_else(|| format!("rect cell {i} expected wet velocity"))?;
            let tu = ts[i]
                .velocity_m_per_s
                .ok_or_else(|| format!("trap cell {i} expected wet velocity"))?;
            assert!(
                (ru - tu).abs() < 2e-2,
                "cell {i} vel diff: rect={ru} trap={tu}"
            );
        }
        Ok(())
    }

    #[test]
    fn trapezoidal_rejects_unsupported_endpoint_policies() -> TestResult {
        let reach = ChannelReach::<CpuRuntime>::new(
            cpu_client(),
            ChannelReachDefinition {
                vertical_datum: "MSL".into(),
                provenance: "trap-endpoint-admission".into(),
                geometry: ChannelGeometry::Trapezoidal {
                    cells: vec![
                        trap_cell("a", 10.0, 4.0, 1.5, 0.0, 0.0),
                        trap_cell("b", 10.0, 4.0, 1.5, 0.0, 0.0),
                    ],
                },
                lateral_bindings: vec![],
                config: ChannelConfig::default(),
            },
            ChannelInitialState {
                time_s: 0.0,
                volume_m3: vec![55.0, 55.0],
                longitudinal_momentum_m4_per_s: vec![0.0, 0.0],
            },
        )?;
        let context = &reach.context;
        let fields = context.fields(&reach.accepted.volume, &reach.accepted.momentum)?;
        let unsupported = [
            ChannelBoundary::Stage { elevation_m: 1.0 },
            ChannelBoundary::Discharge {
                discharge_m3_per_s: 1.0,
            },
            ChannelBoundary::QuiescentReservoir {
                elevation_m: 1.2,
                entrance_loss_coefficient: 0.0,
            },
        ];
        for boundary in unsupported {
            for (left, right) in [
                (boundary.clone(), ChannelBoundary::Wall),
                (ChannelBoundary::Wall, boundary),
            ] {
                let forcing = ChannelForcingInterval {
                    start_s: 0.0,
                    end_s: 1.0,
                    left: left.clone(),
                    right: right.clone(),
                    lateral_inputs: vec![],
                };
                let step_err = reach
                    .step(1.0, &forcing)
                    .err()
                    .ok_or("step admitted unsupported trapezoidal boundary")?;
                assert!(matches!(step_err, ChannelError::InvalidInput { .. }));
                let tl = ChannelTensorBoundary::from_host(&context.client, &left)?;
                let tr = ChannelTensorBoundary::from_host(&context.client, &right)?;
                let flux_err = context
                    .flux(&fields, &tl, &tr)
                    .err()
                    .ok_or("flux admitted unsupported trapezoidal boundary")?;
                assert!(matches!(flux_err, ChannelError::InvalidInput { .. }));
                let speed_err = context
                    .candidate_speed(&fields, &tl, &tr)
                    .err()
                    .ok_or("candidate_speed admitted unsupported trapezoidal boundary")?;
                assert!(matches!(speed_err, ChannelError::InvalidInput { .. }));
            }
        }
        Ok(())
    }

    #[test]
    fn trapezoidal_flux_port_keeps_rest_and_checks_trapezoidal_speed() -> TestResult {
        // Cell parameters: b = 4, z = 2, h = 1 => A = 6, T = 8, c = sqrt(1 * 6 / 8) = sqrt(0.75)
        // I_1 = 1 * (4 * 1 / 2 + 2 * 1 / 3) = 8/3
        let g = 1.0_f64;
        let b = 4.0_f64;
        let z = 2.0_f64;
        let h = 1.0_f64;
        let a = (b + z * h) * h;
        let i1 = g * (0.5 * b * h * h + (z / 3.0) * h * h * h);
        let c: f64 = (g * a / (b + 2.0 * z * h)).sqrt();
        let reach = ChannelReach::<CpuRuntime>::new(
            cpu_client(),
            ChannelReachDefinition {
                vertical_datum: "MSL".into(),
                provenance: "trap-flux-port".into(),
                geometry: ChannelGeometry::Trapezoidal {
                    cells: vec![
                        trap_cell("a", 5.0, b, z, 0.0, 0.0),
                        trap_cell("b", 5.0, b, z, 0.0, 0.0),
                    ],
                },
                lateral_bindings: vec![],
                config: ChannelConfig {
                    gravity: g,
                    ..ChannelConfig::default()
                },
            },
            ChannelInitialState {
                time_s: 0.0,
                volume_m3: vec![a * 5.0; 2],
                longitudinal_momentum_m4_per_s: vec![0.0; 2],
            },
        )?;
        let context = &reach.context;
        let fields = context.fields(&reach.accepted.volume, &reach.accepted.momentum)?;

        // Speed strictly below trapezoidal celerity must reject (also detects if rect sqrt(g*h)=1 was used instead of c=sqrt(0.75)).
        let slow_port = ChannelFluxPort::new(0.0, i1, c * 0.5, Some(2.0), "slow trap port")?;
        let slow = ChannelTensorBoundary::from_host(
            &context.client,
            &ChannelBoundary::FluxPort(slow_port),
        )?;
        let err = context
            .flux(&fields, &slow, &ChannelTensorBoundary::Wall)
            .err()
            .ok_or("slow trapezoidal flux port must reject")?;
        assert!(matches!(err, ChannelError::InvalidInput { .. }), "{err}");

        // Matching pressure port on both ends keeps exact resting equilibrium.
        let rest_port = ChannelFluxPort::new(0.0, i1, c * 1.1, Some(2.0), "rest trap port")?;
        let t_rest = ChannelTensorBoundary::from_host(
            &context.client,
            &ChannelBoundary::FluxPort(rest_port.clone()),
        )?;
        let flux = context.flux(&fields, &t_rest, &t_rest)?;
        assert_eq!(flux.right_pressure.try_to_vec::<f64>()?[0], 0.0);
        assert_eq!(flux.left_pressure.try_to_vec::<f64>()?[2], 0.0);

        let forcing = ChannelForcingInterval {
            start_s: 0.0,
            end_s: 1.0,
            left: ChannelBoundary::FluxPort(rest_port.clone()),
            right: ChannelBoundary::FluxPort(rest_port),
            lateral_inputs: vec![],
        };
        let stepped = reach.step(1.0, &forcing)?.next;
        for cell in stepped.state()? {
            assert!((cell.depth_m - h).abs() < 1e-13);
            assert!(cell.discharge_m3_per_s.abs() < 1e-13);
        }

        // Inflow port on left (outward_water = -0.5) adds exact 0.5 m^3 over 1s.
        let inflow = ChannelFluxPort::new(-0.5, i1 + 0.05, c * 2.0, Some(2.5), "inflow trap port")?;
        let outflow_wall = ChannelBoundary::Wall;
        let step_in = reach
            .step(
                1.0,
                &ChannelForcingInterval {
                    start_s: 0.0,
                    end_s: 1.0,
                    left: ChannelBoundary::FluxPort(inflow),
                    right: outflow_wall,
                    lateral_inputs: vec![],
                },
            )?
            .next;
        let vol_after: f64 = step_in.state()?.iter().map(|s| s.volume_m3).sum();
        assert!((step_in.time() - 1.0).abs() < 1e-13);
        assert!((vol_after - (2.0 * a * 5.0 + 0.5 * step_in.time())).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn trapezoidal_dry_rarefaction_and_wave_bounds_match_physics() -> TestResult {
        let reach = ChannelReach::<CpuRuntime>::new(
            cpu_client(),
            ChannelReachDefinition {
                vertical_datum: "MSL".into(),
                provenance: "trap-rarefaction-physics".into(),
                geometry: ChannelGeometry::Trapezoidal {
                    cells: vec![
                        trap_cell("a", 10.0, 4.0, 2.0, 0.0, 0.0),
                        trap_cell("b", 10.0, 12.0, 0.0, 0.0, 0.0),
                    ],
                },
                lateral_bindings: vec![],
                config: ChannelConfig::default(),
            },
            ChannelInitialState {
                time_s: 0.0,
                volume_m3: vec![160.0, 0.0],
                longitudinal_momentum_m4_per_s: vec![0.0, 0.0],
            },
        )?;
        let context = &reach.context;
        let g = context.definition.config.gravity;

        // z = 0 gives phi = 2 * sqrt(g * h)
        let h = context.tensor(&[2.5])?;
        let phi_rect = context
            .trap_dry_rarefaction_speed(&context.tensor(&[6.0])?, &context.tensor(&[0.0])?, &h)?
            .item::<f64>()?;
        let expected_rect = 2.0 * (g * 2.5_f64).sqrt();
        assert!((phi_rect - expected_rect).abs() < 1e-13);

        // Near-triangular (b -> 0) gives phi = 4 * c = 4 * sqrt(g * h / 2)
        let phi_tri = context
            .trap_dry_rarefaction_speed(&context.tensor(&[1e-14])?, &context.tensor(&[2.0])?, &h)?
            .item::<f64>()?;
        let expected_tri = 4.0 * (g * 2.5_f64 * 0.5).sqrt();
        assert!(
            (phi_tri - expected_tri).abs() / expected_tri < 1e-9,
            "phi_tri={phi_tri}, expected={expected_tri}"
        );

        // Trapezoidal b = 4, z = 2, h = 2.5 vs dense midpoint reference integral
        let b = 4.0_f64;
        let z = 2.0_f64;
        let depth = 2.5_f64;
        let m = 10_000usize;
        let ref_phi: f64 = 2.0
            * (g * depth).sqrt()
            * (0..m)
                .map(|k| {
                    let t = (k as f64 + 0.5) / (m as f64);
                    let t2 = t * t;
                    ((b + 2.0 * z * depth * t2) / (b + z * depth * t2)).sqrt()
                })
                .sum::<f64>()
            / (m as f64);
        let phi_trap = context
            .trap_dry_rarefaction_speed(&context.tensor(&[b])?, &context.tensor(&[z])?, &h)?
            .item::<f64>()?;
        assert!(
            (phi_trap - ref_phi).abs() / ref_phi < 1e-8,
            "phi_trap={phi_trap}, ref_phi={ref_phi}"
        );

        // Check sqrt(A)-weighted Roe velocity in trap_wave_bounds_slice when b > 0, z > 0.
        let TensorGeometry::Trapezoidal(_) = &context.geometry else {
            return Err("expected trapezoidal geometry".into());
        };
        let hl = 1.0_f64;
        let hr = 3.0_f64;
        let ul = 0.2_f64;
        let ur = 1.5_f64;
        let (lower, upper) = context.trap_wave_bounds_slice(
            &context.tensor(&[b])?,
            &context.tensor(&[z])?,
            &context.tensor(&[hl])?,
            &context.tensor(&[hr])?,
            &context.tensor(&[ul])?,
            &context.tensor(&[ur])?,
        )?;
        let al = (b + z * hl) * hl;
        let ar = (b + z * hr) * hr;
        let u_roe = (al.sqrt() * ul + ar.sqrt() * ur) / (al.sqrt() + ar.sqrt());
        let c_roe = (g * (0.5 * b * (hl + hr) + (z / 3.0) * (hl * hl + hl * hr + hr * hr))
            / (b + z * (hl + hr)))
            .sqrt();
        assert!(lower.item::<f64>()? <= u_roe - c_roe + 1e-13);
        assert!(upper.item::<f64>()? >= u_roe + c_roe - 1e-13);

        // Dam-break into dry bed produces dry fronts and preserves mass over variable-section cells.
        let fields = context.fields(&reach.accepted.volume, &reach.accepted.momentum)?;
        let speed = context.candidate_speed(
            &fields,
            &ChannelTensorBoundary::Wall,
            &ChannelTensorBoundary::Wall,
        )?;
        assert!(speed.fronts.is_some());
        let stepped = reach
            .step(
                2.0,
                &ChannelForcingInterval {
                    start_s: 0.0,
                    end_s: 2.0,
                    left: ChannelBoundary::Wall,
                    right: ChannelBoundary::Wall,
                    lateral_inputs: vec![],
                },
            )?
            .next;
        let state = stepped.state()?;
        let total_vol: f64 = state.iter().map(|s| s.volume_m3).sum();
        assert!((total_vol - 160.0).abs() < 1e-12);
        assert!(state[1].depth_m > 0.0);
        Ok(())
    }

    #[test]
    fn trapezoidal_variable_sections_preserve_rest_with_dry_step_and_snapshot_bits() -> TestResult {
        let cells = vec![
            trap_cell("c0", 12.0, 8.0, 2.0, 0.0, 0.03),
            trap_cell("c1", 15.0, 6.0, 1.5, 0.4, 0.025),
            trap_cell("c2", 10.0, 5.0, 0.0, 0.25, 0.04),
            trap_cell("c3", 20.0, 9.0, 3.0, 3.0, 0.035),
        ];
        let eta = 2.0_f64;
        let volumes: Vec<f64> = cells
            .iter()
            .map(|c| {
                if c.bed_elevation_m >= eta {
                    0.0
                } else {
                    let h = eta - c.bed_elevation_m;
                    (c.bottom_width_m + c.side_slope_h_per_v * h) * h * c.length_m
                }
            })
            .collect();
        let def = ChannelReachDefinition {
            vertical_datum: "MSL".into(),
            provenance: "trap-variable-sections-snapshot".into(),
            geometry: ChannelGeometry::Trapezoidal {
                cells: cells.clone(),
            },
            lateral_bindings: vec![],
            config: ChannelConfig::default(),
        };
        let init = ChannelInitialState {
            time_s: 0.0,
            volume_m3: volumes,
            longitudinal_momentum_m4_per_s: vec![0.0; cells.len()],
        };
        let mut reach = ChannelReach::<CpuRuntime>::new(cpu_client(), def, init)?;
        let before_data = reach.snapshot_data()?;
        let imported = reach.import_snapshot(&before_data)?;
        assert!(reach.definition().same_bits(imported.definition()));
        assert_eq!(imported.state()?, reach.state()?);
        assert_eq!(imported.snapshot_data()?, before_data);

        while reach.time() < 10.0 - 1e-9 {
            reach = reach
                .step(
                    10.0,
                    &ChannelForcingInterval {
                        start_s: reach.time(),
                        end_s: 10.0,
                        left: ChannelBoundary::Wall,
                        right: ChannelBoundary::Wall,
                        lateral_inputs: vec![],
                    },
                )?
                .next;
        }
        let state = reach.state()?;
        for (i, (cell, st)) in cells.iter().zip(state.iter()).enumerate() {
            if cell.bed_elevation_m >= eta {
                assert_eq!(st.depth_m, 0.0, "dry cell {i} wetted unexpectedly");
                assert!(st.velocity_m_per_s.is_none());
            } else {
                let stage = cell.bed_elevation_m + st.depth_m;
                assert!(
                    (stage - eta).abs() < 1e-11,
                    "variable-section cell {i} stage drift: got {stage}, expected {eta}"
                );
                let u = st
                    .velocity_m_per_s
                    .ok_or_else(|| format!("wet cell {i} expected velocity"))?;
                assert!(u.abs() < 1e-11, "cell {i} spurious velocity: {u}");
            }
        }
        let snap = reach.snapshot();
        let data = reach.snapshot_data()?;
        let restored = reach.restore(&snap)?;
        let reimported = reach.import_snapshot(&data)?;
        assert!(reach.definition().same_bits(restored.definition()));
        assert!(reach.definition().same_bits(reimported.definition()));
        assert_eq!(restored.state()?, reach.state()?);
        assert_eq!(reimported.state()?, reach.state()?);
        assert_eq!(restored.snapshot_data()?, data);
        assert_eq!(reimported.snapshot_data()?, data);
        Ok(())
    }
}
