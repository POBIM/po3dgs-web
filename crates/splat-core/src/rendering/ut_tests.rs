//! Unscented-transform projection: an f64 host reference, CPU checks of the
//! UT math against EWA and against quadrature of the true projected moments,
//! and GPU checks of the project / visible / backward kernels against the
//! reference (forward values and finite-difference gradients).
//!
//! CPU only: `cargo test --lib ut_tests::cpu`. GPU: `cargo test --lib ut_tests::gpu`.

use crate::rendering::kernels::unscented::{
    Projection, UT_ALPHA, UT_BETA, UT_GAMMA, UT_KAPPA, UT_W0_COV, UT_W0_MEAN, UT_WI,
};

mod reference {
    use super::{Projection, UT_ALPHA, UT_BETA, UT_KAPPA};

    pub type V3 = [f64; 3];
    /// Row-major.
    pub type M3 = [[f64; 3]; 3];

    pub fn add(a: V3, b: V3) -> V3 {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }
    pub fn sub(a: V3, b: V3) -> V3 {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    pub fn scale(a: V3, s: f64) -> V3 {
        [a[0] * s, a[1] * s, a[2] * s]
    }
    pub fn dot(a: V3, b: V3) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    pub fn mat_vec(m: &M3, v: V3) -> V3 {
        [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
    }
    pub fn col(m: &M3, c: usize) -> V3 {
        [m[0][c], m[1][c], m[2][c]]
    }
    pub fn mat_mul(a: &M3, b: &M3) -> M3 {
        let mut out = [[0.0; 3]; 3];
        for (r, row) in out.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = dot(a[r], col(b, c));
            }
        }
        out
    }

    /// Rotation of the normalised `(w, x, y, z)`, as `Quat::to_mat3`.
    pub fn quat_to_mat(q: [f64; 4]) -> M3 {
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        let [w, x, y, z] = q.map(|v| v / n);
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    #[derive(Clone, Copy, Debug)]
    pub struct Lens {
        pub fx: f64,
        pub fy: f64,
        pub cx: f64,
        pub cy: f64,
        /// `None` for pinhole.
        pub kb4: Option<[f64; 4]>,
    }

    impl Lens {
        pub fn project(&self, p: V3) -> [f64; 2] {
            let [x, y, z] = p;
            let r = x.hypot(y);
            match self.kb4 {
                Some([k1, k2, k3, k4]) if r >= 1e-12 => {
                    let t = r.atan2(z);
                    let t2 = t * t;
                    let d = t * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
                    [self.fx * d * x / r + self.cx, self.fy * d * y / r + self.cy]
                }
                _ => [self.fx * x / z + self.cx, self.fy * y / z + self.cy],
            }
        }

        /// Central-difference Jacobian of `project` (rows u, v).
        pub fn jacobian(&self, p: V3) -> [V3; 2] {
            let h = 1e-6 * dot(p, p).sqrt().max(1e-3);
            let mut j = [[0.0; 3]; 2];
            for k in 0..3 {
                let (mut a, mut b) = (p, p);
                a[k] += h;
                b[k] -= h;
                let (pa, pb) = (self.project(a), self.project(b));
                for r in 0..2 {
                    j[r][k] = (pa[r] - pb[r]) / (2.0 * h);
                }
            }
            j
        }

        /// Same cull as the project pass applies to the mean.
        pub fn in_range(&self, p: V3, half_fov: f64) -> bool {
            p.iter().all(|v| v.is_finite())
                && match self.kb4 {
                    None => p[2] >= 0.01,
                    Some(_) => p[0].hypot(p[1]).atan2(p[2]) <= half_fov,
                }
        }
    }

    /// Splat centre and raw 2D covariance `(c00, c01, c11)`.
    #[derive(Clone, Copy, Debug)]
    pub struct Moments {
        pub xy: [f64; 2],
        pub cov: [f64; 3],
        pub valid: bool,
    }

    fn add_outer(cov: &mut [f64; 3], e: [f64; 2], w: f64) {
        cov[0] += w * e[0] * e[0];
        cov[1] += w * e[0] * e[1];
        cov[2] += w * e[1] * e[1];
    }

    /// `axes` are the camera-space columns `sᵢ rᵢ`.
    pub fn ewa(lens: &Lens, mean: V3, axes: [V3; 3]) -> Moments {
        let j = lens.jacobian(mean);
        let mut cov = [0.0; 3];
        for a in axes {
            add_outer(&mut cov, [dot(j[0], a), dot(j[1], a)], 1.0);
        }
        Moments {
            xy: lens.project(mean),
            cov,
            valid: true,
        }
    }

    pub struct Weights {
        pub gamma: f64,
        pub w0_mean: f64,
        pub w0_cov: f64,
        pub wi: f64,
    }

    /// Scaled-UT spread and weights for n = 3 from (α, β, κ).
    pub fn weights() -> Weights {
        let n = 3.0;
        let lambda = UT_ALPHA * UT_ALPHA * (n + UT_KAPPA) - n;
        let w0_mean = lambda / (n + lambda);
        Weights {
            gamma: (n + lambda).sqrt(),
            w0_mean,
            w0_cov: w0_mean + 1.0 - UT_ALPHA * UT_ALPHA + UT_BETA,
            wi: 1.0 / (2.0 * (n + lambda)),
        }
    }

    pub fn ut(lens: &Lens, mean: V3, axes: [V3; 3], moves_centre: bool, half_fov: f64) -> Moments {
        let w = weights();
        let mut points = vec![mean];
        for a in axes {
            points.push(add(mean, scale(a, w.gamma)));
            points.push(sub(mean, scale(a, w.gamma)));
        }
        let valid = points.iter().all(|p| lens.in_range(*p, half_fov));
        let images: Vec<[f64; 2]> = points.iter().map(|p| lens.project(*p)).collect();
        let centre = if moves_centre {
            let mut m = [images[0][0] * w.w0_mean, images[0][1] * w.w0_mean];
            for y in &images[1..] {
                m[0] += w.wi * y[0];
                m[1] += w.wi * y[1];
            }
            m
        } else {
            images[0]
        };
        let mut cov = [0.0; 3];
        for (k, y) in images.iter().enumerate() {
            let wc = if k == 0 { w.w0_cov } else { w.wi };
            add_outer(&mut cov, [y[0] - centre[0], y[1] - centre[1]], wc);
        }
        Moments {
            xy: centre,
            cov,
            valid,
        }
    }

    /// The true projected moments of N(mean, A Aᵀ) by trapezoidal quadrature
    /// over the standard normal (spectrally accurate for these smooth maps):
    /// `(mean and covariance, second moment about project(mean))`.
    pub fn true_moments(lens: &Lens, mean: V3, axes: [V3; 3]) -> (Moments, Moments) {
        let (h, half) = (0.2f64, 30i32);
        let wt: Vec<f64> = (-half..=half)
            .map(|i| (-0.5 * (f64::from(i) * h).powi(2)).exp())
            .collect();
        let y0 = lens.project(mean);
        let (mut total, mut m1, mut m2) = (0.0, [0.0; 2], [0.0; 3]);
        for (a, wa) in wt.iter().enumerate() {
            for (b, wb) in wt.iter().enumerate() {
                for (c, wc) in wt.iter().enumerate() {
                    let z = [a, b, c].map(|i| f64::from(i as i32 - half) * h);
                    let offset = add(
                        add(scale(axes[0], z[0]), scale(axes[1], z[1])),
                        scale(axes[2], z[2]),
                    );
                    let y = lens.project(add(mean, offset));
                    let w = wa * wb * wc;
                    let e = [y[0] - y0[0], y[1] - y0[1]];
                    total += w;
                    m1[0] += w * e[0];
                    m1[1] += w * e[1];
                    add_outer(&mut m2, e, w);
                }
            }
        }
        let m1 = m1.map(|v| v / total);
        let m2 = m2.map(|v| v / total);
        let about_y0 = Moments {
            xy: y0,
            cov: m2,
            valid: true,
        };
        let about_mean = Moments {
            xy: [y0[0] + m1[0], y0[1] + m1[1]],
            cov: [
                m2[0] - m1[0] * m1[0],
                m2[1] - m1[0] * m1[1],
                m2[2] - m1[1] * m1[1],
            ],
            valid: true,
        };
        (about_mean, about_y0)
    }

    /// One splat's raw parameters, as the kernels read them.
    #[derive(Clone, Copy, Debug)]
    pub struct SplatParams {
        pub mean: V3,
        pub quat: [f64; 4],
        pub log_scale: V3,
        pub raw_opac: f64,
        pub min_scale: f64,
    }

    impl SplatParams {
        /// The 10 transform lanes then the raw opacity.
        pub fn flat(&self) -> [f64; 11] {
            let mut f = [0.0; 11];
            f[0..3].copy_from_slice(&self.mean);
            f[3..7].copy_from_slice(&self.quat);
            f[7..10].copy_from_slice(&self.log_scale);
            f[10] = self.raw_opac;
            f
        }

        pub fn with_flat(&self, f: &[f64; 11]) -> Self {
            Self {
                mean: [f[0], f[1], f[2]],
                quat: [f[3], f[4], f[5], f[6]],
                log_scale: [f[7], f[8], f[9]],
                raw_opac: f[10],
                min_scale: self.min_scale,
            }
        }
    }

    /// World-to-camera transform `p_c = rot p + t`.
    #[derive(Clone, Copy, Debug)]
    pub struct View {
        pub rot: M3,
        pub t: V3,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct Rendered {
        pub xy: [f64; 2],
        pub conic: [f64; 3],
        pub alpha: f64,
        pub valid: bool,
    }

    /// The projected splat as the visible pass writes it (no mip filter, so
    /// a 0.3 px² blur and no opacity compensation).
    pub fn render(
        sp: &SplatParams,
        view: &View,
        lens: &Lens,
        projection: Projection,
        half_fov: f64,
        has_min_scale: bool,
    ) -> Rendered {
        let s = sp.log_scale.map(f64::exp);
        let sig = 1.0 / (1.0 + (-sp.raw_opac).exp());
        let (s, alpha) = if has_min_scale {
            let f2 = sp.min_scale * sp.min_scale;
            let floored = s.map(|v| (v * v + f2).sqrt());
            let coef: f64 = (0..3).map(|i| s[i] / floored[i]).product();
            (floored, (sig * coef).clamp(1e-6, 1.0 - 1e-6))
        } else {
            (s, sig)
        };
        let mean_c = add(mat_vec(&view.rot, sp.mean), view.t);
        let rc = mat_mul(&view.rot, &quat_to_mat(sp.quat));
        let axes = [0, 1, 2].map(|i| scale(col(&rc, i), s[i]));
        let m = match projection {
            Projection::Ewa => ewa(lens, mean_c, axes),
            Projection::Ut => ut(lens, mean_c, axes, false, half_fov),
            Projection::UtMean => ut(lens, mean_c, axes, true, half_fov),
            Projection::UtEval3d => panic!("use the ray-response reference for eval3d"),
        };
        let cov = [m.cov[0] + 0.3, m.cov[1], m.cov[2] + 0.3];
        let det = cov[0] * cov[2] - cov[1] * cov[1];
        Rendered {
            xy: m.xy,
            conic: [cov[2] / det, -cov[1] / det, cov[0] / det],
            alpha,
            valid: m.valid,
        }
    }

    pub fn frobenius(a: [f64; 3], b: [f64; 3]) -> f64 {
        ((a[0] - b[0]).powi(2) + 2.0 * (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    pub fn norm(a: [f64; 3]) -> f64 {
        frobenius(a, [0.0; 3])
    }

    /// Camera-space point at polar angle `theta`, azimuth `phi`, distance `d`.
    pub fn direction(theta: f64, phi: f64, d: f64) -> V3 {
        [
            d * theta.sin() * phi.cos(),
            d * theta.sin() * phi.sin(),
            d * theta.cos(),
        ]
    }
}

mod cpu {
    use super::reference::*;
    use super::*;
    use std::f64::consts::PI;

    const DEG: f64 = PI / 180.0;

    fn pinhole() -> Lens {
        Lens {
            fx: 600.0,
            fy: 600.0,
            cx: 480.0,
            cy: 360.0,
            kb4: None,
        }
    }

    fn equidistant() -> Lens {
        Lens {
            fx: 522.0,
            fy: 522.0,
            cx: 960.0,
            cy: 960.0,
            kb4: Some([0.0; 4]),
        }
    }

    fn kb4() -> Lens {
        Lens {
            kb4: Some([-0.012, 0.0016, -0.0002, 0.0]),
            ..equidistant()
        }
    }

    /// Orthonormal frame at `p`: radial (in the plane of the optical axis),
    /// tangential, and along the ray.
    fn frame(p: V3) -> [V3; 3] {
        let ray = scale(p, 1.0 / dot(p, p).sqrt());
        let phi = p[1].atan2(p[0]);
        let tangential = [-phi.sin(), phi.cos(), 0.0];
        let radial = [
            tangential[1] * ray[2] - tangential[2] * ray[1],
            tangential[2] * ray[0] - tangential[0] * ray[2],
            tangential[0] * ray[1] - tangential[1] * ray[0],
        ];
        [radial, tangential, ray]
    }

    #[test]
    fn weights_follow_from_alpha_beta_kappa() {
        let w = weights();
        assert!((w.gamma - f64::from(UT_GAMMA)).abs() < 1e-6);
        assert!((w.w0_mean - f64::from(UT_W0_MEAN)).abs() < 1e-7);
        assert!((w.w0_cov - f64::from(UT_W0_COV)).abs() < 1e-7);
        assert!((w.wi - f64::from(UT_WI)).abs() < 1e-7);
        // Mean weights sum to one.
        assert!((w.w0_mean + 6.0 * w.wi - 1.0).abs() < 1e-12);
    }

    #[test]
    fn projection_switch_gates_by_model() {
        use crate::rendering::kernels::camera_model::CameraModel;
        use crate::rendering::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
        use crate::rendering::projection::{ProjectionOverride, for_camera};
        let kb4 = CameraModel::KannalaBrandt4(KannalaBrandt4Params::default());
        assert_eq!(Projection::Ut.for_model(&kb4), Projection::Ut);
        assert_eq!(
            Projection::Ut.for_model(&CameraModel::Pinhole),
            Projection::Ewa
        );
        let _guard = ProjectionOverride::set(Some(Projection::UtMean));
        assert_eq!(for_camera(&kb4), Projection::UtMean);
        assert_eq!(for_camera(&CameraModel::Pinhole), Projection::Ewa);
        {
            let _detail = ProjectionOverride::set(Some(Projection::UtEval3d));
            assert_eq!(for_camera(&kb4), Projection::UtEval3d);
            for model in [CameraModel::Pinhole, CameraModel::RadialTangential8(Default::default()),
                CameraModel::ThinPrismFisheye(Default::default())] {
                assert_eq!(for_camera(&model), Projection::Ewa);
            }
        }
        assert_eq!(for_camera(&kb4), Projection::UtMean);
    }

    /// (a) A Gaussian small against its distance sees an almost linear
    /// camera, where the UT reproduces `J Σ Jᵀ`.
    #[test]
    fn ut_matches_ewa_for_small_gaussians_in_a_pinhole() {
        let lens = pinhole();
        let mean = [0.4, -0.3, 3.0];
        let r = quat_to_mat([0.9, 0.2, -0.3, 0.1]);
        let s = [0.01, 0.004, 0.002];
        let axes = [0, 1, 2].map(|i| scale(col(&r, i), s[i]));
        let ewa = ewa(&lens, mean, axes);
        for moves in [false, true] {
            let ut = ut(&lens, mean, axes, moves, PI);
            assert!(ut.valid);
            let rel = frobenius(ut.cov, ewa.cov) / norm(ewa.cov);
            assert!(rel < 1e-4, "UT vs EWA relative difference {rel}");
            assert!((ut.xy[0] - ewa.xy[0]).abs() < 1e-2 && (ut.xy[1] - ewa.xy[1]).abs() < 1e-2);
        }
    }

    /// Offsets with no depth component see a pinhole as exactly linear, and
    /// there the UT covariance is `J Σ Jᵀ` whatever the size.
    #[test]
    fn ut_is_exact_for_a_linear_map() {
        let lens = pinhole();
        let mean = [0.5, -0.2, 2.0];
        let axes = [[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 0.0]];
        let ewa = ewa(&lens, mean, axes);
        let ut = ut(&lens, mean, axes, true, PI);
        assert!(frobenius(ut.cov, ewa.cov) / norm(ewa.cov) < 1e-8);
    }

    /// (b) Equidistant fisheye, splat stretched along the radial direction
    /// perpendicular to the ray: the image of an offset `t` is the arc
    /// `f atan(t / d)`, shorter than EWA's tangent `f t / d`. The UT samples
    /// the arc at ±γσ, so its radial variance is smaller and matches the
    /// closed form.
    #[test]
    fn ut_radial_spread_follows_the_arc_off_axis() {
        let lens = equidistant();
        let g = weights().gamma;
        for theta in [60.0 * DEG, 85.0 * DEG, 95.0 * DEG] {
            let (d, sigma, phi) = (2.0, 0.6, 30.0 * DEG);
            let mean = direction(theta, phi, d);
            let [radial, tangential, ray] = frame(mean);
            let axes = [
                scale(radial, sigma),
                scale(tangential, 1e-4),
                scale(ray, 1e-4),
            ];
            let ewa = ewa(&lens, mean, axes);
            let ut = ut(&lens, mean, axes, false, PI);
            // The radial image direction is (cos φ, sin φ).
            let (c, s) = (phi.cos(), phi.sin());
            let var = |m: &Moments| c * c * m.cov[0] + 2.0 * c * s * m.cov[1] + s * s * m.cov[2];
            let arc = (lens.fx * (g * sigma / d).atan() / g).powi(2);
            assert!((var(&ut) - arc).abs() < 1e-6 * arc, "{} vs {arc}", var(&ut));
            let tangent = (lens.fx * sigma / d).powi(2);
            assert!((var(&ewa) - tangent).abs() < 1e-4 * tangent);
            assert!(
                var(&ut) < 0.9 * var(&ewa),
                "theta {theta}: UT {} EWA {}",
                var(&ut),
                var(&ewa)
            );
        }
    }

    /// (b) With real distortion and a sizeable splat (s/d up to 0.125) at
    /// large θ, the UT is closer than EWA to the true projected moments.
    /// Printed per θ with `--nocapture`.
    #[test]
    fn ut_tracks_true_moments_better_than_ewa_at_large_theta() {
        let lens = kb4();
        let r = quat_to_mat([0.8, 0.3, -0.4, 0.2]);
        let s = [0.25, 0.12, 0.06];
        for (theta, phi) in [
            (10.0, 70.0),
            (30.0, 10.0),
            (50.0, 100.0),
            (66.0, 200.0),
            (75.0, 150.0),
            (85.0, 45.0),
            (95.0, 300.0),
        ] {
            let mean = direction(theta * DEG, phi * DEG, 2.0);
            let axes = [0, 1, 2].map(|i| scale(col(&r, i), s[i]));
            let (truth_mean, truth_y0) = true_moments(&lens, mean, axes);
            let ewa = ewa(&lens, mean, axes);
            let ut_y0 = ut(&lens, mean, axes, false, PI);
            let ut_mean = ut(&lens, mean, axes, true, PI);
            let e_ewa = frobenius(ewa.cov, truth_y0.cov) / norm(truth_y0.cov);
            let e_ut = frobenius(ut_y0.cov, truth_y0.cov) / norm(truth_y0.cov);
            let e_ewa_m = frobenius(ewa.cov, truth_mean.cov) / norm(truth_mean.cov);
            let e_ut_m = frobenius(ut_mean.cov, truth_mean.cov) / norm(truth_mean.cov);
            let shift =
                |m: &Moments| (m.xy[0] - truth_mean.xy[0]).hypot(m.xy[1] - truth_mean.xy[1]);
            eprintln!(
                "theta {theta}: second moment about project(mean) err EWA {e_ewa:.4} UT {e_ut:.4}; \
                 covariance err EWA {e_ewa_m:.4} UT-mean {e_ut_m:.4}; \
                 centre err project(mean) {:.3} px, UT mean {:.3} px",
                shift(&ewa),
                shift(&ut_mean),
            );
            // The UT mean is much closer to the true centre everywhere.
            assert!(shift(&ut_mean) < 0.1 * shift(&ewa), "theta {theta}");
            // Near the axis this splat's depth spread (1/z tails) is what
            // neither captures, and the two are within noise of each other.
            if theta >= 60.0 {
                assert!(
                    e_ut < 0.8 * e_ewa,
                    "theta {theta}: UT {e_ut} vs EWA {e_ewa}"
                );
                assert!(
                    e_ut_m < 0.9 * e_ewa_m,
                    "theta {theta}: UT-mean {e_ut_m} vs EWA {e_ewa_m}"
                );
            }
        }
    }

    /// f64 mirror of `ut_cov2d_vjp`: gradients w.r.t. the camera-space mean
    /// and the axes `sᵢ rᵢ`, for `v_cov` in full-matrix convention.
    fn ut_vjp(
        lens: &Lens,
        mean: V3,
        axes: [V3; 3],
        moves_centre: bool,
        v_cov: [f64; 3],
        v_xy: [f64; 2],
    ) -> (V3, [V3; 3]) {
        let w = weights();
        let mut points = vec![mean];
        for a in axes {
            points.push(add(mean, scale(a, w.gamma)));
            points.push(sub(mean, scale(a, w.gamma)));
        }
        let m = ut(lens, mean, axes, moves_centre, PI);
        let wc = |k: usize| {
            if k == 0 {
                if moves_centre { w.w0_cov } else { 0.0 }
            } else {
                w.wi
            }
        };
        let wm = |k: usize| if k == 0 { w.w0_mean } else { w.wi };
        let mut vy: Vec<[f64; 2]> = points
            .iter()
            .enumerate()
            .map(|(k, p)| {
                let y = lens.project(*p);
                let e = [y[0] - m.xy[0], y[1] - m.xy[1]];
                let c = 2.0 * wc(k);
                [
                    c * (v_cov[0] * e[0] + v_cov[1] * e[1]),
                    c * (v_cov[1] * e[0] + v_cov[2] * e[1]),
                ]
            })
            .collect();
        let pulled = vy
            .iter()
            .fold([0.0; 2], |acc, g| [acc[0] + g[0], acc[1] + g[1]]);
        let v_centre = [v_xy[0] - pulled[0], v_xy[1] - pulled[1]];
        for (k, g) in vy.iter_mut().enumerate() {
            let share = if moves_centre {
                wm(k)
            } else if k == 0 {
                1.0
            } else {
                0.0
            };
            g[0] += share * v_centre[0];
            g[1] += share * v_centre[1];
        }
        let vx: Vec<V3> = points
            .iter()
            .zip(&vy)
            .map(|(p, g)| {
                let j = lens.jacobian(*p);
                [0, 1, 2].map(|c| j[0][c] * g[0] + j[1][c] * g[1])
            })
            .collect();
        let v_mean = vx.iter().fold([0.0; 3], |acc, v| add(acc, *v));
        let v_axes = [0, 1, 2].map(|i| scale(sub(vx[1 + 2 * i], vx[2 + 2 * i]), w.gamma));
        (v_mean, v_axes)
    }

    /// The VJP the kernel implements, in f64, against central differences of
    /// the UT forward, for both centres at θ = 10°, 60°, 85° and 95°.
    #[test]
    fn ut_vjp_matches_finite_differences() {
        let lens = kb4();
        let r = quat_to_mat([0.7, 0.1, 0.5, -0.4]);
        let s = [0.09, 0.05, 0.03];
        let v_cov = [0.02, -0.013, 0.017];
        let v_xy = [0.7, -0.4];
        for theta in [10.0, 60.0, 85.0, 95.0] {
            let mean = direction(theta * DEG, 250.0 * DEG, 1.8);
            let axes = [0, 1, 2].map(|i| scale(col(&r, i), s[i]));
            for moves in [false, true] {
                let loss = |mean: V3, axes: [V3; 3]| {
                    let m = ut(&lens, mean, axes, moves, PI);
                    v_xy[0] * m.xy[0]
                        + v_xy[1] * m.xy[1]
                        + v_cov[0] * m.cov[0]
                        + 2.0 * v_cov[1] * m.cov[1]
                        + v_cov[2] * m.cov[2]
                };
                let (v_mean, v_axes) = ut_vjp(&lens, mean, axes, moves, v_cov, v_xy);
                let mut flat = [0.0; 12];
                flat[..3].copy_from_slice(&mean);
                for i in 0..3 {
                    flat[3 + 3 * i..6 + 3 * i].copy_from_slice(&axes[i]);
                }
                let unflat = |f: &[f64; 12]| {
                    (
                        [f[0], f[1], f[2]],
                        [0, 1, 2].map(|i| [f[3 + 3 * i], f[4 + 3 * i], f[5 + 3 * i]]),
                    )
                };
                let mut analytic = [0.0; 12];
                analytic[..3].copy_from_slice(&v_mean);
                for i in 0..3 {
                    analytic[3 + 3 * i..6 + 3 * i].copy_from_slice(&v_axes[i]);
                }
                let scale = analytic.iter().fold(0.0f64, |m, g| m.max(g.abs()));
                for k in 0..12 {
                    let h = 1e-6;
                    let (mut a, mut b) = (flat, flat);
                    a[k] += h;
                    b[k] -= h;
                    let ((ma, aa), (mb, ab)) = (unflat(&a), unflat(&b));
                    let fd = (loss(ma, aa) - loss(mb, ab)) / (2.0 * h);
                    assert!(
                        (fd - analytic[k]).abs() < 1e-5 * scale,
                        "theta {theta} moves {moves} [{k}]: analytic {} vs fd {fd}",
                        analytic[k]
                    );
                }
            }
        }
    }

    /// (c) A sigma point past the model's valid angle culls the splat even
    /// when its mean is inside.
    #[test]
    fn sigma_points_past_the_fov_invalidate_the_splat() {
        let lens = kb4();
        let half_fov = 90.0 * DEG;
        let mean = direction(87.0 * DEG, 0.0, 2.0);
        assert!(lens.in_range(mean, half_fov));
        let [radial, tangential, ray] = frame(mean);
        let small = [
            scale(radial, 0.01),
            scale(tangential, 0.01),
            scale(ray, 0.01),
        ];
        assert!(ut(&lens, mean, small, false, half_fov).valid);
        // √3 · 0.1 / 2 rad ≈ 5° outward along the radial axis.
        let large = [
            scale(radial, 0.1),
            scale(tangential, 0.01),
            scale(ray, 0.01),
        ];
        assert!(!ut(&lens, mean, large, false, half_fov).valid);
        assert!(!ut(&lens, mean, large, true, half_fov).valid);
        // Along the ray the angle does not change.
        let along = [
            scale(radial, 0.01),
            scale(tangential, 0.01),
            scale(ray, 1.0),
        ];
        assert!(ut(&lens, mean, along, false, half_fov).valid);
        // Pinhole: a sigma point behind the near plane.
        let near = [[0.0, 0.0, 0.2], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]];
        assert!(!ut(&pinhole(), [0.0, 0.0, 0.3], near, false, PI).valid);
    }
}

mod gpu {
    use super::Projection;
    use super::reference::*;
    use crate::gpu::kernels::backward::project_backwards;
    use crate::gpu::{
        CubeDevice, CubeTensor, MainBackendBase, create_tensor, create_tensor_from_slice,
    };
    use crate::rendering::camera::calculate_jacobian_clamp_limits;
    use crate::rendering::forward::calc_tile_bounds;
    use crate::rendering::kernels::camera_model::CameraModel;
    use crate::rendering::kernels::camera_model::kannala_brandt_4::KannalaBrandt4Params;
    use crate::rendering::kernels::camera_model::pinhole::PinholeParams;
    use crate::rendering::kernels::{project_forward, project_visible};
    use crate::rendering::shaders::helpers::ProjectUniforms;
    use burn::backend::ops::{FloatTensorOps, IntTensorOps};
    use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
    use burn::tensor::DType;
    use std::f64::consts::PI;

    const DEG: f64 = PI / 180.0;

    struct Rig {
        lens: Lens,
        model: CameraModel,
        world_to_cam: glam::Affine3A,
        half_fov: f32,
        img: glam::UVec2,
    }

    impl Rig {
        /// 1920² KB4 fisheye at f = 522 px, valid to 110°.
        fn kb4() -> Self {
            let k = [-0.012f32, 0.0016, -0.0002, 0.0];
            Self {
                lens: Lens {
                    fx: 522.0,
                    fy: 522.0,
                    cx: 960.0,
                    cy: 960.0,
                    kb4: Some(k.map(f64::from)),
                },
                model: CameraModel::KannalaBrandt4(KannalaBrandt4Params {
                    k1: k[0],
                    k2: k[1],
                    k3: k[2],
                    k4: k[3],
                }),
                world_to_cam: glam::Affine3A::from_rotation_translation(
                    glam::Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.3, 0.2),
                    glam::vec3(0.3, -0.2, 0.5),
                ),
                half_fov: (110.0 * DEG) as f32,
                img: glam::uvec2(1920, 1920),
            }
        }

        fn pinhole() -> Self {
            Self {
                lens: Lens {
                    fx: 600.0,
                    fy: 600.0,
                    cx: 480.0,
                    cy: 360.0,
                    kb4: None,
                },
                model: CameraModel::Pinhole,
                img: glam::uvec2(960, 720),
                half_fov: std::f32::consts::PI,
                ..Self::kb4()
            }
        }

        fn view(&self) -> View {
            let m = self.world_to_cam.matrix3;
            let rot = [0, 1, 2].map(|r| [0, 1, 2].map(|c| f64::from(m.col(c)[r])));
            let t = self.world_to_cam.translation;
            View {
                rot,
                t: [t.x, t.y, t.z].map(f64::from),
            }
        }

        fn uniforms(&self, projection: Projection, n: u32) -> ProjectUniforms {
            let pinhole_params = PinholeParams {
                fx: self.lens.fx as f32,
                fy: self.lens.fy as f32,
                cx: self.lens.cx as f32,
                cy: self.lens.cy as f32,
            };
            let cam = self.world_to_cam.inverse().translation;
            ProjectUniforms {
                viewmat: glam::Mat4::from(self.world_to_cam).to_cols_array_2d(),
                camera_model: self.model,
                half_max_render_fov: self.half_fov,
                pinhole_params,
                img_size: self.img.into(),
                frame_pinhole: pinhole_params,
                frame_offset: [0, 0],
                tile_bounds: calc_tile_bounds(self.img).into(),
                camera_position: [cam.x, cam.y, cam.z, 0.0],
                sh_degree: 0,
                sh_eval_degree: 0,
                projection,
                total_splats: n,
                num_visible: n,
                jacobian_clamp_limits: calculate_jacobian_clamp_limits(
                    self.img,
                    pinhole_params,
                    self.model,
                ),
            }
        }

        /// A splat at camera-space polar angle `theta` / azimuth `phi` (deg),
        /// stored in f32 and read back as f64 so the reference sees exactly
        /// the kernel's inputs.
        fn splat(
            &self,
            (theta, phi, dist): (f64, f64, f64),
            quat: [f32; 4],
            log_scale: [f32; 3],
            min_scale: f32,
        ) -> SplatParams {
            let p_c = glam::DVec3::from(direction(theta * DEG, phi * DEG, dist)).as_vec3();
            let world = self.world_to_cam.inverse().transform_point3(p_c);
            SplatParams {
                mean: [world.x, world.y, world.z].map(f64::from),
                quat: quat.map(f64::from),
                log_scale: log_scale.map(f64::from),
                raw_opac: 2.0,
                min_scale: f64::from(min_scale),
            }
        }
    }

    fn f32s(splats: &[SplatParams], pick: impl Fn(&SplatParams) -> Vec<f64>) -> Vec<f32> {
        splats
            .iter()
            .flat_map(|s| pick(s).into_iter().map(|v| v as f32))
            .collect()
    }

    struct Inputs {
        device: CubeDevice,
        transforms: CubeTensor,
        coeffs: CubeTensor,
        raw_opac: CubeTensor,
        min_scale: CubeTensor,
        identity: CubeTensor,
    }

    async fn upload(splats: &[SplatParams]) -> Inputs {
        let device = CubeDevice::Wgpu(crate::gpu::test_helpers::test_device().await);
        let n = splats.len();
        let transforms = f32s(splats, |s| s.flat()[..10].to_vec());
        let ids: Vec<u32> = (0..n as u32).collect();
        Inputs {
            transforms: create_tensor_from_slice(&transforms, &device, DType::F32),
            coeffs: create_tensor_from_slice(&vec![0.1f32; n * 3], &device, DType::F32),
            raw_opac: create_tensor_from_slice(
                &f32s(splats, |s| vec![s.raw_opac]),
                &device,
                DType::F32,
            ),
            min_scale: create_tensor_from_slice(
                &f32s(splats, |s| vec![s.min_scale]),
                &device,
                DType::F32,
            ),
            identity: create_tensor_from_slice(&ids, &device, DType::U32),
            device,
        }
    }

    async fn read_f32(t: CubeTensor) -> Vec<f32> {
        MainBackendBase::float_into_data(t)
            .await
            .expect("readback")
            .try_into_vec::<f32>()
            .expect("f32")
    }

    async fn read_u32(t: CubeTensor) -> Vec<u32> {
        MainBackendBase::int_into_data(t)
            .await
            .expect("readback")
            .try_into_vec::<u32>()
            .expect("u32")
    }

    /// `project_visible_kernel` over all splats: 9 lanes each.
    async fn run_visible(
        rig: &Rig,
        projection: Projection,
        splats: &[SplatParams],
        has_min_scale: bool,
    ) -> Vec<f32> {
        let n = splats.len();
        let inp = upload(splats).await;
        let d = &inp.device;
        let counts = create_tensor_from_slice(&[n as u32, 0, n as u32, 0], d, DType::U32);
        let projected = create_tensor([n, 9], d, DType::F32);
        let client = inp.transforms.client.clone();
        let cube_dim = CubeDim::new_1d(project_visible::WG_SIZE);
        project_visible::project_visible_kernel::launch(
            &client,
            calculate_cube_count_elemwise(&client, n, cube_dim),
            cube_dim,
            inp.transforms.into_tensor_arg(),
            inp.coeffs.into_tensor_arg(),
            inp.raw_opac.into_tensor_arg(),
            inp.min_scale.into_tensor_arg(),
            counts.into_tensor_arg(),
            inp.identity.into_tensor_arg(),
            create_tensor([n], d, DType::U32).into_tensor_arg(),
            projected.clone().into_tensor_arg(),
            rig.uniforms(projection, n as u32).to_launch_object(),
            false,
            has_min_scale,
            0,
            0,
            rig.model,
            projection,
        );
        read_f32(projected).await
    }

    /// `project_forward_kernel`: the global ids that survive the cull.
    async fn run_cull(rig: &Rig, projection: Projection, splats: &[SplatParams]) -> Vec<u32> {
        let n = splats.len();
        let inp = upload(splats).await;
        let d = &inp.device;
        let zero = || create_tensor_from_slice(&[0u32], d, DType::U32);
        let totals = create_tensor_from_slice(&[0u32, 0], d, DType::U32);
        let global_from_compact = create_tensor([n], d, DType::U32);
        let client = inp.transforms.client.clone();
        let cube_dim = CubeDim::new_1d(project_forward::WG_SIZE);
        project_forward::project_forward_kernel::launch(
            &client,
            calculate_cube_count_elemwise(&client, n, cube_dim),
            cube_dim,
            zero().into_tensor_arg(),
            inp.transforms.into_tensor_arg(),
            inp.raw_opac.into_tensor_arg(),
            inp.min_scale.into_tensor_arg(),
            global_from_compact.clone().into_tensor_arg(),
            create_tensor([n], d, DType::U32).into_tensor_arg(),
            create_tensor([n, project_forward::SPLAT_OUT as usize], d, DType::U32).into_tensor_arg(),
            create_tensor([n], d, DType::F32).into_tensor_arg(),
            totals.clone().into_tensor_arg(),
            rig.uniforms(projection, n as u32).to_launch_object(),
            false,
            false,
            false,
            rig.model,
            crate::rendering::depth_key::distance_depth(&rig.model),
            projection,
            false,
        );
        let visible = read_u32(totals).await[0] as usize;
        let mut ids = read_u32(global_from_compact).await[..visible].to_vec();
        ids.sort_unstable();
        ids
    }

    /// `project_backwards_kernel` with upstream grads `v` (10 lanes per
    /// splat): per splat the 10 transform grads then the raw-opacity grad.
    async fn run_backward(
        rig: &Rig,
        projection: Projection,
        splats: &[SplatParams],
        v: &[[f32; 10]],
        has_min_scale: bool,
    ) -> Vec<[f32; 11]> {
        let n = splats.len();
        let inp = upload(splats).await;
        let d = &inp.device;
        let rows = n + 1;
        let upstream: Vec<f32> = v.iter().flatten().copied().collect();
        let [opac_at, weight_at, len] = project_backwards::parts(rows, 256);
        let v_rows = create_tensor([len], d, DType::F32);
        let client = inp.transforms.client.clone();
        let cube_dim = CubeDim::new_1d(project_backwards::WG_SIZE);
        project_backwards::project_backwards_kernel::launch(
            &client,
            calculate_cube_count_elemwise(&client, rows, cube_dim),
            cube_dim,
            inp.transforms.into_tensor_arg(),
            inp.coeffs.into_tensor_arg(),
            inp.raw_opac.into_tensor_arg(),
            inp.min_scale.into_tensor_arg(),
            inp.identity.into_tensor_arg(),
            create_tensor_from_slice(&upstream, d, DType::F32).into_tensor_arg(),
            v_rows.clone().into_tensor_arg(),
            create_tensor([rows * 3], d, DType::F32).into_tensor_arg(),
            create_tensor([1, 6], d, DType::F32).into_tensor_arg(),
            rig.uniforms(projection, n as u32).to_launch_object(),
            1u32,
            opac_at as u32,
            weight_at as u32,
            false,
            has_min_scale,
            0,
            0,
            rig.model,
            projection,
            false,
            false,
            true,
        );
        let grads = read_f32(v_rows).await;
        (0..n)
            .map(|i| {
                let mut g = [0.0f32; 11];
                g[..10].copy_from_slice(&grads[(i + 1) * 10..][..10]);
                g[10] = grads[opac_at + i + 1];
                g
            })
            .collect()
    }

    fn assert_close(what: &str, got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol,
            "{what}: got {got}, want {want} (|diff| {} > {tol})",
            (got - want).abs()
        );
    }

    /// Splats at θ = 10°, 60°, 85° and 95°, 10–20 px across.
    fn test_splats(rig: &Rig, min_scale: f32) -> Vec<SplatParams> {
        [
            ((10.0, 20.0, 2.5), [0.9, 0.2, -0.3, 0.1], [-2.6, -3.2, -3.9]),
            (
                (60.0, 140.0, 2.0),
                [0.5, -0.4, 0.6, 0.3],
                [-2.3, -2.9, -3.5],
            ),
            (
                (85.0, 250.0, 1.8),
                [0.7, 0.1, 0.5, -0.4],
                [-2.4, -2.7, -3.6],
            ),
            (
                (95.0, 330.0, 2.2),
                [0.3, 0.8, -0.2, 0.4],
                [-2.5, -3.0, -3.3],
            ),
        ]
        .map(|(at, q, s)| rig.splat(at, q, s, min_scale))
        .to_vec()
    }

    /// The visible pass writes the reference centre, conic and opacity, for
    /// both UT centres (and EWA), at θ = 10°, 60°, 85° and 95°.
    #[tokio::test]
    async fn ut_forward_matches_reference() {
        let rig = Rig::kb4();
        let view = rig.view();
        let splats = test_splats(&rig, 0.01);
        for projection in [Projection::Ut, Projection::UtMean, Projection::Ewa] {
            let out = run_visible(&rig, projection, &splats, true).await;
            for (i, sp) in splats.iter().enumerate() {
                let r = render(
                    sp,
                    &view,
                    &rig.lens,
                    projection,
                    f64::from(rig.half_fov),
                    true,
                );
                assert!(r.valid);
                let lanes = &out[i * 9..i * 9 + 9];
                let what = format!("{projection:?} splat {i}");
                assert_close(&format!("{what} x"), f64::from(lanes[0]), r.xy[0], 0.02);
                assert_close(&format!("{what} y"), f64::from(lanes[1]), r.xy[1], 0.02);
                let scale = r.conic.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                for k in 0..3 {
                    let what = format!("{what} conic {k}");
                    assert_close(&what, f64::from(lanes[2 + k]), r.conic[k], 2e-3 * scale);
                }
                assert_close(&format!("{what} alpha"), f64::from(lanes[5]), r.alpha, 1e-5);
            }
        }
    }

    /// UT and EWA agree for small splats in a pinhole (the kernels support
    /// it, though the host keeps pinhole on EWA).
    #[tokio::test]
    async fn ut_matches_ewa_for_small_pinhole_splats() {
        let rig = Rig::pinhole();
        let splats: Vec<SplatParams> = [(5.0, 20.0, 3.0), (20.0, 100.0, 3.0), (30.0, 250.0, 3.0)]
            .map(|at| rig.splat(at, [0.9, 0.2, -0.3, 0.1], [-5.0, -5.5, -6.0], 0.0))
            .to_vec();
        let ewa = run_visible(&rig, Projection::Ewa, &splats, false).await;
        for projection in [Projection::Ut, Projection::UtMean] {
            let ut = run_visible(&rig, projection, &splats, false).await;
            for i in 0..splats.len() {
                let (a, b) = (&ut[i * 9..i * 9 + 9], &ewa[i * 9..i * 9 + 9]);
                let scale = b[2..5].iter().fold(0.0f32, |m, v| m.max(v.abs()));
                for k in 0..2 {
                    assert!(
                        (a[k] - b[k]).abs() < 1e-2,
                        "{projection:?} splat {i} xy {k}: {} vs {}",
                        a[k],
                        b[k]
                    );
                }
                for k in 2..5 {
                    let diff = (a[k] - b[k]).abs();
                    assert!(
                        diff < 2e-3 * scale,
                        "{projection:?} splat {i} conic {k}: {} vs {}",
                        a[k],
                        b[k]
                    );
                }
            }
        }
    }

    /// (c) on the GPU: the UT culls a splat whose sigma points cross the
    /// valid angle while its mean is inside; EWA keeps it.
    #[tokio::test]
    async fn ut_culls_splats_with_sigma_points_past_the_fov() {
        let mut rig = Rig::kb4();
        rig.half_fov = (90.0 * DEG) as f32;
        let q = [1.0, 0.0, 0.0, 0.0];
        let splats = vec![
            rig.splat((60.0, 30.0, 2.0), q, [-3.5; 3], 0.0),
            // Isotropic, so some axis has a radial share >= 1/√3: its sigma
            // points reach >= 87° + atan(√3 · 0.15 / 2 / √3) ≈ 91.3°.
            rig.splat((87.0, 120.0, 2.0), q, [0.15f32.ln(); 3], 0.0),
            rig.splat((92.0, 200.0, 2.0), q, [-3.5; 3], 0.0),
        ];
        assert_eq!(run_cull(&rig, Projection::Ewa, &splats).await, vec![0, 1]);
        assert_eq!(run_cull(&rig, Projection::Ut, &splats).await, vec![0]);
        assert_eq!(run_cull(&rig, Projection::UtMean, &splats).await, vec![0]);
    }

    /// Finite-difference check of the backward through the UT, with EWA as a
    /// control of the harness: mean, quaternion, log-scale (through the scale
    /// floor) and raw opacity, for KB4 at θ = 10°, 60°, 85° and 95°. The
    /// centre and the covariance paths are checked separately so neither
    /// hides inside the other's magnitude.
    #[tokio::test]
    async fn ut_backward_matches_finite_differences() {
        let rig = Rig::kb4();
        let view = rig.view();
        let half_fov = f64::from(rig.half_fov);
        let splats = test_splats(&rig, 0.02);
        // dL = v_xy·xy + v_conic·conic + v_alpha·alpha.
        let centre_only = |i: usize| {
            let s = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            [0.7 * s, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        };
        let cov_only = |i: usize| {
            let s = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            [0.0, 0.0, 40.0, -25.0 * s, 30.0, 0.0, 0.0, 0.0, 0.3 * s, 0.0]
        };
        let upstreams: [fn(usize) -> [f32; 10]; 2] = [centre_only, cov_only];
        for upstream in upstreams {
            let v: Vec<[f32; 10]> = (0..splats.len()).map(upstream).collect();
            for projection in [Projection::Ut, Projection::UtMean, Projection::Ewa] {
                let got = run_backward(&rig, projection, &splats, &v, true).await;
                for (i, sp) in splats.iter().enumerate() {
                    let vi = v[i].map(f64::from);
                    let loss = |p: &SplatParams| {
                        let r = render(p, &view, &rig.lens, projection, half_fov, true);
                        vi[0] * r.xy[0]
                            + vi[1] * r.xy[1]
                            + vi[2] * r.conic[0]
                            + vi[3] * r.conic[1]
                            + vi[4] * r.conic[2]
                            + vi[8] * r.alpha
                    };
                    let base = sp.flat();
                    let fd: Vec<f64> = (0..11)
                        .map(|k| {
                            let h = 1e-5 * base[k].abs().max(1.0);
                            let (mut a, mut b) = (base, base);
                            a[k] += h;
                            b[k] -= h;
                            (loss(&sp.with_flat(&a)) - loss(&sp.with_flat(&b))) / (2.0 * h)
                        })
                        .collect();
                    let overall = fd.iter().fold(0.0f64, |m, g| m.max(g.abs()));
                    let groups = [
                        ("mean", 0..3),
                        ("quat", 3..7),
                        ("log_scale", 7..10),
                        ("raw_opac", 10..11),
                    ];
                    for (name, range) in groups {
                        let scale = fd[range.clone()].iter().fold(0.0f64, |m, g| m.max(g.abs()));
                        if vi[2] != 0.0 {
                            assert!(
                                scale > 1e-6,
                                "{projection:?} splat {i}: {name} gradient not exercised"
                            );
                        }
                        let tol = 3e-3 * scale.max(1e-3 * overall) + 1e-7;
                        for k in range {
                            let g = f64::from(got[i][k]);
                            assert!(
                                (g - fd[k]).abs() <= tol,
                                "{projection:?} splat {i} {name}[{k}]: kernel {g} vs finite difference {} (tol {tol})",
                                fd[k]
                            );
                        }
                    }
                }
            }
        }
    }

    /// End to end through the render: with the override, KB4 renders take the
    /// UT (large off-axis splats render differently), tiny splats render as
    /// with EWA, and gradients stay finite.
    #[tokio::test]
    async fn ut_render_end_to_end_kb4() {
        use crate::rendering::Splats;
        use crate::rendering::camera::Camera;
        use crate::rendering::gaussian_splats::SplatRenderMode;
        use crate::rendering::projection::ProjectionOverride;
        use burn::module::Module;
        use burn::tensor::Device;

        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let d = d.autodiff();
        let model = CameraModel::KannalaBrandt4(KannalaBrandt4Params {
            k1: -0.012,
            k2: 0.0016,
            k3: -0.0002,
            k4: 0.0,
        });
        let camera = Camera::new(
            glam::Vec3::ZERO,
            glam::Quat::IDENTITY,
            3.4,
            3.4,
            glam::vec2(0.5, 0.5),
            model,
        );
        let img = glam::uvec2(256, 256);
        let scene = |log_scale: f32| {
            let mut means = vec![];
            for t in [10.0, 40.0, 70.0, 85.0, 95.0] {
                for p in [0.0, 120.0, 240.0] {
                    means.extend(direction(t * DEG, p * DEG, 2.5).map(|v| v as f32));
                }
            }
            let n = means.len() / 3;
            Splats::from_raw(
                means,
                (0..n).flat_map(|_| [0.9, 0.2, -0.3, 0.1]).collect(),
                vec![log_scale; n * 3],
                (0..n * 3).map(|i| (i % 5) as f32 * 0.3 - 0.5).collect(),
                vec![2.0; n],
                SplatRenderMode::Default,
                &d,
            )
            .train()
        };
        let render = async |splats: &Splats, projection: Projection| {
            let _guard = ProjectionOverride::set(Some(projection));
            let out = crate::rendering::backward::render_splats(
                splats.clone(),
                &camera,
                img,
                glam::Vec3::ZERO,
            )
            .await;
            let pixels = out
                .img
                .clone()
                .inner()
                .into_data_async()
                .await
                .unwrap()
                .try_into_vec::<f32>()
                .unwrap();
            let g = out.img.sum().backward();
            let grad = splats.transforms.grad(&g).unwrap();
            let grad = grad
                .into_data_async()
                .await
                .unwrap()
                .try_into_vec::<f32>()
                .unwrap();
            (pixels, grad)
        };
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        let tiny = scene(-6.0);
        let (ewa, _) = render(&tiny, Projection::Ewa).await;
        let (ut, grad) = render(&tiny, Projection::Ut).await;
        assert!(ut.iter().chain(&grad).all(|v| v.is_finite()));
        assert!(
            max_diff(&ewa, &ut) < 0.02,
            "tiny splats: UT vs EWA {}",
            max_diff(&ewa, &ut)
        );

        let large = scene(-1.6);
        let (ewa, _) = render(&large, Projection::Ewa).await;
        for projection in [Projection::Ut, Projection::UtMean] {
            let (ut, grad) = render(&large, projection).await;
            assert!(
                ut.iter().chain(&grad).all(|v| v.is_finite()),
                "{projection:?}"
            );
            assert!(
                max_diff(&ewa, &ut) > 1e-3,
                "{projection:?}: the override must reach the kernels"
            );
        }
    }
}
