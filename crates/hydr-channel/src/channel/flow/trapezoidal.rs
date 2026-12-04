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
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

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
        + UnaryOps<R>,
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

    fn trap_celerity(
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

    fn trap_wave_bounds(
        &self,
        geometry: &TrapezoidalGeometry<R>,
        faces: &TrapFaceStates<R>,
    ) -> Result<(Tensor<R>, Tensor<R>), ChannelError> {
        let c = &self.client;
        let zero = self.constant(&faces.left_h, 0.0)?;
        let c_l = self.trap_celerity(&geometry.face_bottom_width, &geometry.face_side_slope, &faces.left_h)?;
        let c_r = self.trap_celerity(&geometry.face_bottom_width, &geometry.face_side_slope, &faces.right_h)?;
        let wet_l = c.gt(&faces.left_h, &zero)?;
        let wet_r = c.gt(&faces.right_h, &zero)?;
        let u_l = c.where_cond(&wet_l, &faces.left_u, &zero)?;
        let u_r = c.where_cond(&wet_r, &faces.right_u, &zero)?;

        let s_l_l = c.sub(&u_l, &c_l)?;
        let s_l_r = c.sub(&u_r, &c_r)?;
        let s_r_l = c.add(&u_l, &c_l)?;
        let s_r_r = c.add(&u_r, &c_r)?;

        // Dry-bed rarefaction wave speed: u_wet +/- 2 c_wet when one side is dry.
        let dry_l = c.sub(&u_r, &c.mul_scalar(&c_r, 2.0)?)?;
        let dry_r = c.add(&u_l, &c.mul_scalar(&c_l, 2.0)?)?;
        let both_wet = c.mul(&wet_l, &wet_r)?;
        // Einfeldt / Roe-averaged wave speeds (matches rectangular HLL when z == 0).
        let sqrt_hl = c.sqrt(&faces.left_h)?;
        let sqrt_hr = c.sqrt(&faces.right_h)?;
        let sum_sqrt = c.add(&sqrt_hl, &sqrt_hr)?;
        let safe_sum = c.where_cond(&both_wet, &sum_sqrt, &self.constant(&sum_sqrt, 1.0)?)?;
        let u_roe = c.div(
            &c.add(&c.mul(&sqrt_hl, &u_l)?, &c.mul(&sqrt_hr, &u_r)?)?,
            &safe_sum,
        )?;
        let h_roe = c.mul_scalar(&c.add(&faces.left_h, &faces.right_h)?, 0.5)?;
        let c_roe = self.trap_celerity(
            &geometry.face_bottom_width,
            &geometry.face_side_slope,
            &h_roe,
        )?;
        let lower_wet = c.minimum(&c.minimum(&s_l_l, &s_l_r)?, &c.sub(&u_roe, &c_roe)?)?;
        let upper_wet = c.maximum(&c.maximum(&s_r_l, &s_r_r)?, &c.add(&u_roe, &c_roe)?)?;
        let lower_one = c.where_cond(&wet_l, &s_l_l, &c.where_cond(&wet_r, &dry_l, &zero)?)?;
        let upper_one = c.where_cond(&wet_r, &s_r_r, &c.where_cond(&wet_l, &dry_r, &zero)?)?;
        let lower = c.where_cond(&both_wet, &lower_wet, &lower_one)?;
        let upper = c.where_cond(&both_wet, &upper_wet, &upper_one)?;
        Ok((lower, upper))
    }

    pub(super) fn trapezoidal_speed(
        &self,
        geometry: &TrapezoidalGeometry<R>,
        fields: &Fields<R>,
        left_boundary: &ChannelTensorBoundary<R>,
        right_boundary: &ChannelTensorBoundary<R>,
    ) -> Result<CflSpeeds<R>, ChannelError> {
        let faces = self.trap_reconstruct(geometry, fields, left_boundary, right_boundary)?;
        let (lower, upper) = self.trap_wave_bounds(geometry, &faces)?;
        let outer: FaceSpeeds<R> = self.directional_speeds(&lower, &upper)?;
        Ok(CflSpeeds {
            outer,
            internal: None,
            fronts: None,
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
        let faces = self.trap_reconstruct(geometry, fields, left_boundary, right_boundary)?;
        let (lower, upper) = self.trap_wave_bounds(geometry, &faces)?;
        let speed = self.directional_speeds(&lower, &upper)?;

        let zero = self.constant(&faces.left_h, 0.0)?;
        let one = self.constant(&faces.left_h, 1.0)?;
        let wet_l = c.gt(&faces.left_h, &zero)?;
        let wet_r = c.gt(&faces.right_h, &zero)?;
        let u_l = c.where_cond(&wet_l, &faces.left_u, &zero)?;
        let u_r = c.where_cond(&wet_r, &faces.right_u, &zero)?;

        let fb = &geometry.face_bottom_width;
        let fz = &geometry.face_side_slope;
        let a_l = self.trap_area(fb, fz, &faces.left_h)?;
        let a_r = self.trap_area(fb, fz, &faces.right_h)?;
        let q_l = c.mul(&a_l, &u_l)?;
        let q_r = c.mul(&a_r, &u_r)?;
        let p_l_rec = self.trap_pressure(fb, fz, &faces.left_h)?;
        let p_r_rec = self.trap_pressure(fb, fz, &faces.right_h)?;
        let fq_l = c.add(&c.mul(&q_l, &u_l)?, &p_l_rec)?;
        let fq_r = c.add(&c.mul(&q_r, &u_r)?, &p_r_rec)?;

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

        // Enforce exact zero water flux at wall boundaries
        let water = if matches!(left_boundary, ChannelTensorBoundary::Wall)
            || matches!(right_boundary, ChannelTensorBoundary::Wall)
        {
            let mut vals = water.to_vec::<f64>();
            if matches!(left_boundary, ChannelTensorBoundary::Wall) {
                vals[0] = 0.0;
            }
            if matches!(right_boundary, ChannelTensorBoundary::Wall) {
                vals[count] = 0.0;
            }
            Tensor::<R>::from_slice(&vals, &[count + 1], self.client.device())?
        } else {
            water
        };

        // Well-balanced hydrostatic pressure corrections: I_1(cell) - I_1(reconstructed face)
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
            prescribed_water: None,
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
            dry_fronts: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::channel::{
        ChannelBoundary, ChannelConfig, ChannelForcingInterval, ChannelGeometry,
        ChannelInitialState, ChannelReach, ChannelReachDefinition, RectangularChannelCell,
        TrapezoidalChannelCell,
    };
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime, ParallelismConfig};

    fn cpu_client() -> CpuClient {
        CpuClient::new(CpuDevice::new()).with_parallelism(ParallelismConfig::new(Some(1), None))
    }

    #[test]
    fn trapezoidal_lake_at_rest_over_variable_bed_is_exact() {
        let beds = [0.0, 0.35, 0.85, 0.5, 0.2, 0.0, 0.45, 0.1];
        let eta = 3.0;
        let b = 10.0;
        let z = 2.0;
        let dx = 100.0;
        let cells: Vec<_> = beds
            .iter()
            .enumerate()
            .map(|(i, &bed)| TrapezoidalChannelCell {
                id: format!("c{i}"),
                length_m: dx,
                bottom_width_m: b,
                side_slope_h_per_v: z,
                bed_elevation_m: bed,
                maximum_depth_m: 10.0,
                manning_n: 0.03,
            })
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
        let mut reach = ChannelReach::<CpuRuntime>::new(cpu_client(), def, init).unwrap();
        while reach.time() < 120.0 - 1e-9 {
            let forcing = ChannelForcingInterval {
                start_s: reach.time(),
                end_s: 120.0,
                left: ChannelBoundary::Wall,
                right: ChannelBoundary::Wall,
                lateral_inputs: vec![],
            };
            reach = reach.step(120.0, &forcing).unwrap().next;
        }
        let state = reach.state().unwrap();
        for (i, cell) in state.iter().enumerate() {
            let stage = beds[i] + cell.depth_m;
            assert!(
                (stage - eta).abs() < 1e-11,
                "cell {i} stage drift: got {stage}, expected {eta}"
            );
            let vel = cell.velocity_m_per_s.unwrap_or(0.0);
            assert!(vel.abs() < 1e-11, "cell {i} spurious velocity: {vel}");
        }
    }

    #[test]
    fn trapezoidal_uniform_manning_normal_depth_benchmark() {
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
            .map(|i| TrapezoidalChannelCell {
                id: format!("c{i}"),
                length_m: dx,
                bottom_width_m: b,
                side_slope_h_per_v: z,
                bed_elevation_m: (n_cells - 1 - i) as f64 * dx * s0,
                maximum_depth_m: 10.0,
                manning_n: n_manning,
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
        let mut reach = ChannelReach::<CpuRuntime>::new(cpu_client(), def, init).unwrap();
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
            reach = reach.step(300.0, &forcing).unwrap().next;
        }
        let state = reach.state().unwrap();
        let mid = &state[n_cells / 2];
        assert!(
            (mid.depth_m - h_n).abs() / h_n < 0.015,
            "normal depth mismatch: got {}, expected {}",
            mid.depth_m,
            h_n
        );
        let mid_u = mid.velocity_m_per_s.unwrap_or(0.0);
        assert!(
            (mid_u - u_n).abs() / u_n < 0.02,
            "normal velocity mismatch: got {mid_u}, expected {u_n}"
        );
    }

    #[test]
    fn trapezoidal_zero_slope_matches_rectangular_channel() {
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
                    .map(|i| TrapezoidalChannelCell {
                        id: format!("c{i}"),
                        length_m: dx,
                        bottom_width_m: w,
                        side_slope_h_per_v: 0.0,
                        bed_elevation_m: 0.0,
                        maximum_depth_m: 10.0,
                        manning_n: 0.025,
                    })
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
        let mut rect = ChannelReach::<CpuRuntime>::new(cpu_client(), rect_def, init.clone()).unwrap();
        let mut trap = ChannelReach::<CpuRuntime>::new(cpu_client(), trap_def, init).unwrap();
        while rect.time() < 40.0 - 1e-9 {
            let forcing = ChannelForcingInterval {
                start_s: rect.time(),
                end_s: 40.0,
                left: ChannelBoundary::Wall,
                right: ChannelBoundary::Wall,
                lateral_inputs: vec![],
            };
            rect = rect.step(40.0, &forcing).unwrap().next;
        }
        while trap.time() < 40.0 - 1e-9 {
            let forcing = ChannelForcingInterval {
                start_s: trap.time(),
                end_s: 40.0,
                left: ChannelBoundary::Wall,
                right: ChannelBoundary::Wall,
                lateral_inputs: vec![],
            };
            trap = trap.step(40.0, &forcing).unwrap().next;
        }
        let rs = rect.state().unwrap();
        let ts = trap.state().unwrap();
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
            let ru = rs[i].velocity_m_per_s.unwrap_or(0.0);
            let tu = ts[i].velocity_m_per_s.unwrap_or(0.0);
            assert!(
                (ru - tu).abs() < 2e-2,
                "cell {i} vel diff: rect={ru} trap={tu}"
            );
        }
    }
}
