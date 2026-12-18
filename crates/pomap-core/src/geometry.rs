// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/geometry.rs (f4d9086); see NOTICE.
//! Calibrated spherical two-view geometry. No reference pose input.
use anyhow::{Result, ensure};
use nalgebra::{DMatrix, Matrix3, UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pose {
    #[serde(with = "hamilton")]
    pub rotation: UnitQuaternion<f64>,
    pub translation: Vector3<f64>,
}
impl Pose {
    pub fn identity() -> Self {
        Self {
            rotation: UnitQuaternion::identity(),
            translation: Vector3::zeros(),
        }
    }
    pub fn center(&self) -> Vector3<f64> {
        self.rotation.inverse() * -self.translation
    }
    pub fn transform(&self, p: Vector3<f64>) -> Vector3<f64> {
        self.rotation * p + self.translation
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Verification {
    pub label: String,
    pub reason: String,
    pub pose: Option<Pose>,
    pub inliers: Vec<usize>,
    pub trials: usize,
    pub median_parallax_degrees: f64,
}
pub fn triangulate(
    a: Vector3<f64>,
    b: Vector3<f64>,
    pose: &Pose,
    min_angle: f64,
) -> Option<Vector3<f64>> {
    let world_b = pose.rotation.inverse() * b;
    let center = pose.center();
    let dot = a.dot(&world_b).clamp(-1., 1.);
    let determinant = 1. - dot * dot;
    if determinant < min_angle.sin().powi(2) || determinant < 1e-12 {
        return None;
    }
    let depth = (a.dot(&center) - dot * world_b.dot(&center)) / determinant;
    let other = (dot * a.dot(&center) - world_b.dot(&center)) / determinant;
    if depth <= 0. || other <= 0. {
        return None;
    }
    let point = (depth * a + center + other * world_b) * 0.5;
    if !point.iter().all(|v| v.is_finite())
        || point.dot(&a) <= 0.
        || pose.transform(point).dot(&b) <= 0.
    {
        return None;
    }
    Some(point)
}
pub fn epipolar(e: &Matrix3<f64>, a: Vector3<f64>, b: Vector3<f64>) -> f64 {
    let ea = e * a;
    let eb = e.transpose() * b;
    let denominator = ea.norm().min(eb.norm());
    if denominator < 1e-12 {
        return f64::INFINITY;
    }
    (b.dot(&ea).abs() / denominator).clamp(0., 1.).asin()
}
/// Relative pose mapping camera `a` coordinates into camera `b` coordinates (`p_b = R * p_a + t`),
/// returning `None` if the baseline is degenerate or non-finite.
pub fn relative_pose(pa: &Pose, pb: &Pose) -> Option<Pose> {
    let rotation = pb.rotation * pa.rotation.inverse();
    let translation = pb.translation - rotation * pa.translation;
    let norm = translation.norm();
    if !norm.is_finite() || norm < 1e-8 || !rotation.coords.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(Pose {
        rotation,
        translation,
    })
}
fn pose_essential(pose: &Pose) -> Option<Matrix3<f64>> {
    let norm = pose.translation.norm();
    if !norm.is_finite() || norm <= 1e-12 || !pose.rotation.coords.iter().all(|v| v.is_finite()) {
        return None;
    }
    let t = pose.translation / norm;
    let e = crate::ba::skew(t) * pose.rotation.to_rotation_matrix().matrix();
    e.iter().all(|v| v.is_finite()).then_some(e)
}
/// Same angular decision without sqrt/asin; retain the original decision near
/// floating-point boundaries and extreme scales.
pub fn epipolar_within(e: &Matrix3<f64>, a: Vector3<f64>, b: Vector3<f64>, threshold: f64) -> bool {
    if !threshold.is_finite() || threshold <= 0.0 || threshold >= std::f64::consts::FRAC_PI_2 {
        return epipolar(e, a, b) <= threshold;
    }
    let et = e.transpose();
    epipolar_within_fast(e, &et, a, b, threshold, threshold.sin().powi(2))
}
#[inline]
fn epipolar_within_fast(
    e: &Matrix3<f64>,
    et: &Matrix3<f64>,
    a: Vector3<f64>,
    b: Vector3<f64>,
    threshold: f64,
    sin2_threshold: f64,
) -> bool {
    let ea = e * a;
    let ea2 = ea.norm_squared();
    if !ea2.is_finite() || ea2 <= 1.00000000000001e-24 {
        return epipolar(e, a, b) <= threshold;
    }
    let dot = b.dot(&ea);
    let lhs = dot * dot;
    let rhs_a = sin2_threshold * ea2;
    if !lhs.is_finite() || !rhs_a.is_finite() {
        return epipolar(e, a, b) <= threshold;
    }
    // Since den = min(ea2, eb2) <= ea2, rhs = sin2 * den <= rhs_a.
    // Reject immediately without computing E^T * b when clearly outside.
    if lhs > rhs_a && (lhs - rhs_a) > 32. * f64::EPSILON * lhs {
        return false;
    }
    let eb = et * b;
    let eb2 = eb.norm_squared();
    let den = ea2.min(eb2);
    let rhs = sin2_threshold * den;
    if !den.is_finite()
        || !rhs.is_finite()
        || den <= 1.00000000000001e-24
        || (lhs - rhs).abs() <= 32. * f64::EPSILON * lhs.max(rhs)
    {
        return epipolar(e, a, b) <= threshold;
    }
    lhs <= rhs
}
/// Conservative Wald SPRT decision threshold A: false rejection probability of a truly better
/// model is bounded above by 1 / A = 0.05%.
const SPRT_A: f64 = 2000.0;
#[derive(Clone, Copy)]
struct SprtParams {
    log_inlier: f64,
    log_outlier: f64,
    log_threshold: f64,
}
impl SprtParams {
    fn new(eps: f64, delta: f64, a: f64) -> Self {
        Self {
            log_inlier: (delta / eps).ln(),
            log_outlier: ((1.0 - delta) / (1.0 - eps)).ln(),
            log_threshold: a.ln(),
        }
    }
}
enum SupportOutcome {
    Accepted,
    Rejected { inliers: usize, tested: usize },
}
#[allow(clippy::too_many_arguments)]
fn support_into(
    e: &Matrix3<f64>,
    rays: &[(Vector3<f64>, Vector3<f64>)],
    eval_order: &[usize],
    threshold: f64,
    sin2_threshold: f64,
    best: Option<usize>,
    fast: bool,
    sprt: Option<SprtParams>,
    out: &mut Vec<usize>,
) -> SupportOutcome {
    out.clear();
    let total = rays.len();
    let et = e.transpose();
    let mut log_lambda = 0.0f64;
    for (checked, &idx) in eval_order.iter().enumerate() {
        let (a, b) = rays[idx];
        let inside = if fast {
            epipolar_within_fast(e, &et, a, b, threshold, sin2_threshold)
        } else {
            epipolar(e, a, b) <= threshold
        };
        if inside {
            out.push(idx);
            if let Some(s) = sprt {
                log_lambda += s.log_inlier;
            }
        } else if let Some(s) = sprt {
            log_lambda += s.log_outlier;
            if log_lambda > s.log_threshold {
                return SupportOutcome::Rejected {
                    inliers: out.len(),
                    tested: checked + 1,
                };
            }
        }
        // Exact branch-and-bound: stop once even all remaining rays cannot beat `best`.
        if fast && best.is_some_and(|target| out.len() + total - checked - 1 <= target) {
            return SupportOutcome::Rejected {
                inliers: out.len(),
                tested: checked + 1,
            };
        }
    }
    if best.is_some_and(|target| out.len() <= target) {
        return SupportOutcome::Rejected {
            inliers: out.len(),
            tested: total,
        };
    }
    out.sort_unstable();
    SupportOutcome::Accepted
}
fn support_full(
    e: &Matrix3<f64>,
    rays: &[(Vector3<f64>, Vector3<f64>)],
    threshold: f64,
    sin2_threshold: f64,
    fast: bool,
) -> Vec<usize> {
    let et = e.transpose();
    let mut good = Vec::new();
    for (i, &(a, b)) in rays.iter().enumerate() {
        let inside = if fast {
            epipolar_within_fast(e, &et, a, b, threshold, sin2_threshold)
        } else {
            epipolar(e, a, b) <= threshold
        };
        if inside {
            good.push(i);
        }
    }
    good
}
fn mean_epipolar_sq(
    e: &Matrix3<f64>,
    rays: &[(Vector3<f64>, Vector3<f64>)],
    indices: &[usize],
) -> f64 {
    if indices.is_empty() {
        return f64::INFINITY;
    }
    let et = e.transpose();
    let mut sum = 0.0;
    for &i in indices {
        let (a, b) = rays[i];
        let ea = e * a;
        let eb = et * b;
        let den = ea.norm_squared().min(eb.norm_squared());
        if den <= 1e-24 || !den.is_finite() {
            return f64::INFINITY;
        }
        sum += b.dot(&ea).powi(2) / den;
    }
    sum / indices.len() as f64
}
/// Factors an Essential matrix `E` into `(R, t_hat)` such that `[t_hat]_x R` equals `E` up to
/// positive scale.
fn factor_essential(e: &Matrix3<f64>) -> Option<(UnitQuaternion<f64>, Vector3<f64>)> {
    if !e.iter().all(|v| v.is_finite()) {
        return None;
    }
    let svd = e.svd(true, true);
    let (Some(mut u), Some(mut vt)) = (svd.u, svd.v_t) else {
        return None;
    };
    if svd.singular_values[1] < 1e-12 || !svd.singular_values[0].is_finite() {
        return None;
    }
    if u.determinant() < 0.0 {
        u.column_mut(2).neg_mut();
    }
    if vt.determinant() < 0.0 {
        vt.row_mut(2).neg_mut();
    }
    // W^T = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] satisfies [u_3]_x (U W^T V^T) = U diag(1, 1, 0) V^T.
    let wt = Matrix3::new(0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let r_mat = u * wt * vt;
    if !r_mat.iter().all(|v| v.is_finite()) {
        return None;
    }
    let t = u.column(2).into_owned();
    let t_norm = t.norm();
    if !t_norm.is_finite() || t_norm < 1e-12 {
        return None;
    }
    Some((UnitQuaternion::from_matrix(&r_mat), t / t_norm))
}
/// Local 5-DOF damped Levenberg-Marquardt refinement of `E = [t_hat]_x R` on `SO(3) x S^2`
/// minimizing Huber-weighted spherical epipolar error over `indices`.
fn refine_essential_nonlinear(
    e: &Matrix3<f64>,
    rays: &[(Vector3<f64>, Vector3<f64>)],
    indices: &[usize],
    threshold: f64,
    iterations: usize,
) -> Option<Matrix3<f64>> {
    if indices.len() < 8 {
        return None;
    }
    let (mut r, mut t) = factor_essential(e)?;
    let huber = 0.5 * threshold.sin();
    let eval_cost = |r: &UnitQuaternion<f64>, t: &Vector3<f64>| -> f64 {
        let mut cost = 0.0;
        let mut used = 0usize;
        for &i in indices {
            let (a, b) = rays[i];
            let p = r * a;
            let tp = t.cross(&p);
            let tb = t.cross(&b);
            let d2 = tp.norm_squared().min(tb.norm_squared());
            if d2 <= 1e-18 {
                continue;
            }
            let res = b.dot(&tp).abs() / d2.sqrt();
            cost += if res <= huber {
                0.5 * res * res
            } else {
                huber * (res - 0.5 * huber)
            };
            used += 1;
        }
        if used < 5 { f64::INFINITY } else { cost }
    };
    let mut cost = eval_cost(&r, &t);
    if !cost.is_finite() {
        return None;
    }
    let mut damping = 1e-3f64;
    for _ in 0..iterations {
        let b_tan = crate::ba::tangent(t);
        let mut h = nalgebra::SMatrix::<f64, 5, 5>::zeros();
        let mut g = nalgebra::SVector::<f64, 5>::zeros();
        let mut used = 0usize;
        for &i in indices {
            let (a, b) = rays[i];
            let p = r * a;
            let tp = t.cross(&p);
            let tb = t.cross(&b);
            let d2_p = tp.norm_squared();
            let d2_b = tb.norm_squared();
            let use_p = d2_p <= d2_b;
            let d2 = if use_p { d2_p } else { d2_b };
            if d2 <= 1e-18 {
                continue;
            }
            let d = d2.sqrt();
            let c = b.dot(&tp);
            let res = c / d;
            let abs_res = res.abs();
            let weight = if abs_res <= huber { 1.0 } else { huber / abs_res };

            // Exact tangent Jacobian of r = c / d on SO(3) x S^2:
            //   c = b . (t x p),  dc/dw = p x (b x t),  dc/dtau = B_tan * (p x b)
            //   d = sqrt(1 - s^2),  d(1/d) = (s / d^3) ds
            let dc_dw = p.cross(&b.cross(&t));
            let dc_dtau = b_tan * p.cross(&b);
            let (s, ds_dw, ds_dtau) = if use_p {
                (t.dot(&p), p.cross(&t), b_tan * p)
            } else {
                (t.dot(&b), Vector3::zeros(), b_tan * b)
            };
            let inv_d = 1.0 / d;
            let denom_coeff = (c * s) / (d2 * d);
            let jr = dc_dw * inv_d + ds_dw * denom_coeff;
            let jt = dc_dtau * inv_d + ds_dtau * denom_coeff;

            let j = nalgebra::SVector::<f64, 5>::new(jr.x, jr.y, jr.z, jt.x, jt.y);
            h += (j * j.transpose()) * weight;
            g += j * (weight * res);
            used += 1;
        }
        if used < 5 {
            break;
        }
        let mut accepted = false;
        for _ in 0..5 {
            let mut h_damped = h;
            for k in 0..5 {
                let diag = h_damped[(k, k)].max(1e-6);
                h_damped[(k, k)] += damping * diag;
            }
            let Some(step) = h_damped.cholesky().map(|chol| chol.solve(&-g)) else {
                damping *= 10.0;
                continue;
            };
            if !step.iter().all(|v| v.is_finite()) {
                damping *= 10.0;
                continue;
            }
            let w = Vector3::new(step[0], step[1], step[2]);
            let tau = nalgebra::Vector2::new(step[3], step[4]);
            let trial_r = UnitQuaternion::from_scaled_axis(w) * r;
            let trial_t_vec = t + b_tan.transpose() * tau;
            let t_norm = trial_t_vec.norm();
            if !t_norm.is_finite() || t_norm < 1e-12 {
                damping *= 10.0;
                continue;
            }
            let trial_t = trial_t_vec / t_norm;
            let trial_cost = eval_cost(&trial_r, &trial_t);
            if trial_cost < cost {
                let improved = cost - trial_cost;
                r = trial_r;
                t = trial_t;
                cost = trial_cost;
                damping = (damping * 0.3).max(1e-9);
                accepted = true;
                if step.norm() < 1e-9 || improved <= 1e-12 * cost.max(1.0) {
                    let refined = crate::ba::skew(t) * r.to_rotation_matrix().matrix();
                    return refined.iter().all(|v| v.is_finite()).then_some(refined);
                }
                break;
            }
            damping *= 10.0;
            if damping > 1e8 {
                break;
            }
        }
        if !accepted {
            break;
        }
    }
    let refined = crate::ba::skew(t) * r.to_rotation_matrix().matrix();
    refined.iter().all(|v| v.is_finite()).then_some(refined)
}
/// Positive depth along BOTH rays, angular triangulation and reprojection gates.
pub fn ray_depth_valid(a: Vector3<f64>, b: Vector3<f64>, pose: &Pose) -> bool {
    triangulate(a, b, pose, 0.1f64.to_radians()).is_some_and(|p| {
        let limit = 0.3f64.to_radians().cos();
        p.normalize().dot(&a) >= limit && pose.transform(p).normalize().dot(&b) >= limit
    })
}
fn essential(rays: &[(Vector3<f64>, Vector3<f64>)], indices: &[usize]) -> Option<Matrix3<f64>> {
    if indices.len() < 8 {
        return None;
    }
    let mut a = DMatrix::zeros(indices.len().max(9), 9);
    for (row, &i) in indices.iter().enumerate() {
        let (x, y) = rays[i];
        for j in 0..3 {
            for k in 0..3 {
                a[(row, j * 3 + k)] = y[j] * x[k];
            }
        }
    }
    let svd = a.svd(false, true);
    if svd.singular_values[7] < svd.singular_values[0] * 1e-7 {
        return None;
    }
    let vt = svd.v_t?;
    let last = vt.row(8);
    let e = Matrix3::from_fn(|r, c| last[r * 3 + c]);
    let svd = e.svd(true, true);
    let u = svd.u?;
    let vt = svd.v_t?;
    let v = (svd.singular_values[0] + svd.singular_values[1]) * 0.5;
    Some(u * Matrix3::from_diagonal(&Vector3::new(v, v, 0.)) * vt)
}
fn ray_rotation(
    rays: &[(Vector3<f64>, Vector3<f64>)],
    indices: &[usize],
) -> Option<UnitQuaternion<f64>> {
    if indices.len() < 3 {
        return None;
    }
    let covariance = indices
        .iter()
        .map(|&i| rays[i].1 * rays[i].0.transpose())
        .sum::<Matrix3<f64>>();
    let svd = covariance.svd(true, true);
    if svd.singular_values[1] < 1e-8 {
        return None;
    }
    let u = svd.u?;
    let vt = svd.v_t?;
    let mut d = Matrix3::identity();
    d[(2, 2)] = (u * vt).determinant().signum();
    Some(UnitQuaternion::from_matrix(&(u * d * vt)))
}
struct Random(u64);
impl Random {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn sample(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut v = Vec::with_capacity(k);
        while v.len() < k {
            // Reduce in u64: wasm32 would drop the high bits first and draw another sample.
            let x = (self.next_u64() % n as u64) as usize;
            if !v.contains(&x) {
                v.push(x)
            }
        }
        v
    }
}
/// Deterministic Fisher-Yates permutation so SPRT evaluates rays in IID order, independent of
/// original match order or PROSAC confidence sorting.
fn shuffled_indices(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = Random(seed.max(1));
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    order
}
/// Chum & Matas (CVPR 2005) Progressive Sample Consensus sampler.
/// Draws progressively from the highest-confidence prefix `order[0..n]` before smoothly
/// transitioning to uniform RANSAC over all `N` correspondences.
struct Prosac {
    order: Vec<usize>,
    rank_of: Vec<usize>,
    m: usize,
    n: usize,
    t: usize,
    t_prime: usize,
    t_n: f64,
    last_step: usize,
}
impl Prosac {
    fn new(order: Vec<usize>, m: usize, t_cap: usize) -> Self {
        let total = order.len();
        let mut rank_of = vec![0usize; total];
        for (rank, &idx) in order.iter().enumerate() {
            rank_of[idx] = rank;
        }
        let mut t_n = t_cap.max(1) as f64;
        for i in 0..m {
            t_n *= (m - i) as f64 / (total - i) as f64;
        }
        Self {
            order,
            rank_of,
            m,
            n: m,
            t: 0,
            t_prime: 1,
            t_n,
            last_step: 1,
        }
    }
    fn sample(&mut self, rng: &mut Random) -> Vec<usize> {
        let total = self.order.len();
        self.t += 1;
        if self.n < total && self.t > self.t_prime {
            let step = if self.n >= 128 && total > 2048 {
                (total / 1024).max(1)
            } else {
                1
            };
            let target_n = (self.n + step).min(total);
            let mut t_n_next = self.t_n;
            for cur in self.n..target_n {
                t_n_next *= (cur + 1) as f64 / (cur + 1 - self.m) as f64;
            }
            let delta = (t_n_next - self.t_n).ceil().max(1.0);
            self.t_prime = self.t_prime.saturating_add(delta as usize);
            self.t_n = t_n_next;
            self.last_step = target_n - self.n;
            self.n = target_n;
        }
        if self.n == self.m {
            self.order[..self.m].to_vec()
        } else if self.n < total {
            if self.last_step == 1 {
                let mut idx = rng.sample(self.n - 1, self.m - 1);
                idx.push(self.n - 1);
                idx.into_iter().map(|i| self.order[i]).collect()
            } else {
                rng.sample(self.n, self.m)
                    .into_iter()
                    .map(|i| self.order[i])
                    .collect()
            }
        } else {
            rng.sample(total, self.m)
        }
    }
    /// Conservative Chum & Matas non-randomness + maximality stopping bound over top-ranked
    /// prefixes once `best` already satisfies the global support gate.
    fn stop_limit(&self, best: &[usize], sprt_factor: f64) -> Option<usize> {
        let total = self.order.len();
        if best.len() < 30 || best.len() * 5 < total {
            return None;
        }
        let mut ranks: Vec<usize> = best.iter().map(|&idx| self.rank_of[idx]).collect();
        ranks.sort_unstable();
        let mut min_needed: Option<usize> = None;
        for k in 30..=ranks.len() {
            let n_star = ranks[k - 1] + 1;
            if n_star < 30 || k * 2 < n_star {
                continue;
            }
            // Non-randomness gate inside U_{n_star}: k - m far above chance (delta <= 0.05).
            if k <= self.m || ((k - self.m) as f64) < (0.15 * (n_star - self.m) as f64).max(12.0) {
                continue;
            }
            let p = (k as f64 / n_star as f64).powi(self.m as i32) * sprt_factor;
            if p <= 0.0 {
                continue;
            }
            let needed = if p >= 1.0 {
                1
            } else {
                (0.001f64.ln() / (-p).ln_1p()).ceil() as usize
            };
            let needed = needed.max(25);
            min_needed = Some(min_needed.map_or(needed, |prev| prev.min(needed)));
        }
        min_needed
    }
}
fn decompose(e: Matrix3<f64>) -> Vec<Pose> {
    let svd = e.svd(true, true);
    let mut u = svd.u.unwrap();
    let mut vt = svd.v_t.unwrap();
    if u.determinant() < 0. {
        u.column_mut(2).neg_mut();
    }
    if vt.determinant() < 0. {
        vt.row_mut(2).neg_mut();
    }
    let w = Matrix3::new(0., -1., 0., 1., 0., 0., 0., 0., 1.);
    let mut out = Vec::new();
    for r in [u * w * vt, u * w.transpose() * vt] {
        for sign in [-1., 1.] {
            out.push(Pose {
                rotation: UnitQuaternion::from_matrix(&r),
                translation: sign * u.column(2).into_owned(),
            });
        }
    }
    out
}
pub fn verify(rays: &[(Vector3<f64>, Vector3<f64>)], seed: u64) -> Result<Verification> {
    verify_impl(rays, None, seed, true, true, None, None)
}
/// Calibrated spherical two-view verification with optional match confidences (for PROSAC
/// progressive sampling) and optional coarse relative pose prior (`a -> b`).
pub fn verify_guided(
    rays: &[(Vector3<f64>, Vector3<f64>)],
    confidences: Option<&[f32]>,
    seed: u64,
    initial_pose: Option<&Pose>,
) -> Result<Verification> {
    verify_impl(rays, confidences, seed, true, true, initial_pose, None)
}

/// Research-only ordered CPU speculation. Call inside a bounded shared Rayon pool.
/// Zero lookahead records the reference RNG state without speculative work.
#[derive(Default, Debug, Serialize)]
pub struct LookaheadAudit {
    pub rotation_rng: u64,
    pub final_rng: u64,
    pub logical_trials: usize,
    pub solved_trials: usize,
}
#[allow(clippy::too_many_arguments)]
fn verify_impl(
    rays: &[(Vector3<f64>, Vector3<f64>)],
    confidences: Option<&[f32]>,
    seed: u64,
    five: bool,
    fast: bool,
    initial_pose: Option<&Pose>,
    mut cpu: Option<(usize, &mut LookaheadAudit)>,
) -> Result<Verification> {
    ensure!(
        rays.iter()
            .all(|(a, b)| a.iter().chain(b.iter()).all(|v| v.is_finite())
                && (a.norm() - 1.).abs() < 1e-8
                && (b.norm() - 1.).abs() < 1e-8),
        "non-unit/nonfinite bearings"
    );
    if let Some(conf) = confidences {
        ensure!(conf.len() == rays.len(), "confidence length mismatch");
        ensure!(
            conf.iter().all(|c| c.is_finite()),
            "nonfinite match confidences"
        );
    }
    let result = |label: &str, reason: &str, inliers, pose, trials, parallax| Verification {
        label: label.into(),
        reason: reason.into(),
        pose,
        inliers,
        trials,
        median_parallax_degrees: parallax,
    };
    if rays.len() < 30 {
        return Ok(result(
            "rejected",
            "fewer than 30 matches",
            vec![],
            None,
            0,
            0.,
        ));
    }
    let threshold = 0.15f64.to_radians();
    let sin2_threshold = threshold.sin().powi(2);
    let cos_threshold = threshold.cos();
    let all: Vec<_> = (0..rays.len()).collect();
    let mut rng = Random(seed.max(1));
    let mut rotation_best = Vec::new();
    let mut best_rotation = None;
    for trial in 0..200 {
        let sample = if trial == 0 {
            all.clone()
        } else {
            rng.sample(rays.len(), 3)
        };
        if let Some(r) = ray_rotation(rays, &sample) {
            let mut good = Vec::new();
            for (i, &(a, b)) in rays.iter().enumerate() {
                let dot = (r * a).dot(&b);
                let inside = if !fast || (dot - cos_threshold).abs() <= 32. * f64::EPSILON {
                    dot.clamp(-1., 1.).acos() < threshold
                } else {
                    dot > cos_threshold
                };
                if inside {
                    good.push(i);
                }
                if fast && good.len() + rays.len() - i - 1 <= rotation_best.len() {
                    good.clear();
                    break;
                }
            }
            if good.len() > rotation_best.len() {
                rotation_best = good;
                best_rotation = Some(r);
            }
        }
    }
    if let Some((_, audit)) = &mut cpu {
        audit.rotation_rng = rng.0;
        audit.final_rng = rng.0;
    }
    if rotation_best.len() >= 30 && rotation_best.len() as f64 / rays.len() as f64 >= 0.7 {
        return Ok(result(
            "rotation_only",
            "robust ray rotation explains >=70%; cannot seed depth",
            rotation_best,
            Some(Pose {
                rotation: best_rotation.unwrap(),
                translation: Vector3::zeros(),
            }),
            200,
            0.,
        ));
    }
    let mut best = Vec::new();
    let mut best_e = None;
    let mut trials = 0;
    let sample_size = if five { 5 } else { 8 };
    // Any accepted model must reach at least 30 inliers and 20% support, so 99.9% confidence
    // never needs more trials than the bound for that minimum passable inlier ratio.
    let min_pass_ratio = (30.0 / rays.len() as f64).max(0.2).min(1.0);
    let min_success = min_pass_ratio.powi(sample_size as i32);
    let mut limit = if min_success >= 1.0 {
        1
    } else if min_success > 0.0 {
        ((0.001f64.ln() / (-min_success).ln_1p()).ceil() as usize).min(50000)
    } else {
        50000
    };
    let eval_order = shuffled_indices(rays.len(), seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut prosac = confidences.and_then(|conf| {
        let (min_c, max_c) = conf
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &c| {
                (lo.min(c), hi.max(c))
            });
        if max_c > min_c {
            let mut order: Vec<usize> = (0..rays.len()).collect();
            order.sort_by(|&i, &j| conf[j].total_cmp(&conf[i]).then_with(|| i.cmp(&j)));
            let t_cap = (limit / 4).clamp(200, 2000);
            Some(Prosac::new(order, sample_size, t_cap))
        } else {
            None
        }
    });
    let mut initial_e = initial_pose.and_then(pose_essential);
    let mut cpu_pending = std::collections::VecDeque::new();
    const MAX_LO_RUNS: usize = 16;
    let mut lo_runs = 0usize;
    let mut sprt_inliers_bad = 0usize;
    let mut sprt_tested_bad = 0usize;
    let mut sprt_delta = 0.05f64;
    let mut scratch = Vec::with_capacity(rays.len());
    while trials < limit {
        ensure!(
            !crate::features::STOP.load(std::sync::atomic::Ordering::Relaxed),
            "interrupted"
        );
        if best.len() == rays.len() {
            break;
        }
        trials += 1;
        let mut is_initial_trial = false;
        let hypotheses = if let Some(e) = initial_e.take() {
            // This deterministic hypothesis does not consume a random sample.
            trials -= 1;
            is_initial_trial = true;
            vec![(e, u32::MAX)]
        } else if cpu.as_ref().is_some_and(|(size, _)| *size > 0) {
            if cpu_pending.is_empty() {
                use rayon::prelude::*;
                let (size, audit) = cpu.as_mut().unwrap();
                // Sampling has no best-hypothesis dependency. Commit RNG only when
                // consuming a logical trial; discard speculative tail state/roots.
                let mut speculative = Random(rng.0);
                let samples: Vec<_> = (0..(*size).min(limit - trials + 1)).map(|_| {
                    let sample: Vec<_> = speculative.sample(rays.len(), 5).into_iter().map(|i| rays[i]).collect();
                    (speculative.0, sample)
                }).collect();
                let roots: Vec<_> = samples.par_iter().map(|(state, sample)| {
                    (*state, crate::five_point::solve(sample).into_iter().map(|e| (e, u32::MAX)).collect::<Vec<_>>())
                }).collect();
                audit.solved_trials += roots.len();
                cpu_pending.extend(roots);
            }
            let (state, roots) = cpu_pending.pop_front().unwrap();
            rng.0 = state;
            roots
        } else {
            let sample = if let Some(prosac) = prosac.as_mut() {
                prosac.sample(&mut rng)
            } else {
                rng.sample(rays.len(), sample_size)
            };
            let roots = if five {
                crate::five_point::solve(&sample.iter().map(|&i| rays[i]).collect::<Vec<_>>())
            } else {
                essential(rays, &sample).into_iter().collect()
            };
            roots.into_iter().map(|e| (e, u32::MAX)).collect()
        };
        if let Some((size, audit)) = &mut cpu {
            audit.final_rng = rng.0;
            audit.logical_trials = trials;
            if *size == 0 { audit.solved_trials = trials; }
        }
        for (e, support_count) in hypotheses {
            if support_count as usize <= best.len() {
                continue;
            }
            let sprt = if fast && !is_initial_trial && best.len() >= 12 {
                let eps = (best.len() as f64 / rays.len() as f64).min(0.95);
                if eps >= 0.20 {
                    let delta = sprt_delta.min(eps * 0.5);
                    Some(SprtParams::new(eps, delta, SPRT_A))
                } else {
                    None
                }
            } else {
                None
            };
            let mut e = e;
            let mut good = match support_into(
                &e,
                rays,
                &eval_order,
                threshold,
                sin2_threshold,
                Some(best.len()),
                fast,
                sprt,
                &mut scratch,
            ) {
                SupportOutcome::Accepted => scratch.clone(),
                SupportOutcome::Rejected { inliers, tested } => {
                    if sprt.is_some() && tested > 0 && inliers * 2 <= tested {
                        sprt_inliers_bad = sprt_inliers_bad.saturating_add(inliers);
                        sprt_tested_bad = sprt_tested_bad.saturating_add(tested);
                        sprt_delta = ((sprt_inliers_bad as f64 + 1.0)
                            / (sprt_tested_bad as f64 + 20.0))
                            .clamp(0.01, 0.15);
                    }
                    if is_initial_trial {
                        Vec::new()
                    } else {
                        continue;
                    }
                }
            };
            // A coarse pose prior can be ~0.2-0.5 deg off; snap it via one coarse-threshold
            // nonlinear LM pass before scoring at the strict 0.15 deg gate.
            if is_initial_trial && good.len() < 30 {
                let coarse_threshold = threshold * 3.0;
                let coarse_good = support_full(
                    &e,
                    rays,
                    coarse_threshold,
                    coarse_threshold.sin().powi(2),
                    fast,
                );
                if coarse_good.len() >= 12
                    && let Some(snapped) = refine_essential_nonlinear(
                        &e,
                        rays,
                        &coarse_good,
                        coarse_threshold,
                        8,
                    )
                {
                    let snapped_good =
                        support_full(&snapped, rays, threshold, sin2_threshold, fast);
                    if snapped_good.len() > good.len() {
                        good = snapped_good;
                        e = snapped;
                    }
                }
            }
            if good.len() > best.len() {
                let prev_best_len = best.len();
                let meaningful = is_initial_trial
                    || prev_best_len == 0
                    || good.len() >= prev_best_len + 2
                    || (good.len() >= 30 && prev_best_len < 30);
                let min_lo = if is_initial_trial { 8 } else { 12 };
                if good.len() >= min_lo && meaningful && lo_runs < MAX_LO_RUNS {
                    lo_runs += 1;
                    let mut current_err = mean_epipolar_sq(&e, rays, &good);
                    for _ in 0..3 {
                        let mut improved_count = false;
                        if let Some(refined) =
                            refine_essential_nonlinear(&e, rays, &good, threshold, 8)
                        {
                            let ref_support =
                                support_full(&refined, rays, threshold, sin2_threshold, fast);
                            if ref_support.len() > good.len() {
                                current_err = mean_epipolar_sq(&refined, rays, &ref_support);
                                good = ref_support;
                                e = refined;
                                improved_count = true;
                            } else if ref_support.len() == good.len() {
                                let err = mean_epipolar_sq(&refined, rays, &ref_support);
                                if err.is_finite() && err < current_err {
                                    good = ref_support;
                                    e = refined;
                                }
                            }
                        }
                        if !improved_count {
                            if let Some(refined) = essential(rays, &good) {
                                let ref_support =
                                    support_full(&refined, rays, threshold, sin2_threshold, fast);
                                if ref_support.len() > good.len() {
                                    current_err = mean_epipolar_sq(&refined, rays, &ref_support);
                                    good = ref_support;
                                    e = refined;
                                    improved_count = true;
                                }
                            }
                        }
                        if !improved_count {
                            break;
                        }
                    }
                }
                best = good;
                best_e = Some(e);
                if best.len() == rays.len() {
                    limit = trials;
                    break;
                }
                let ratio = best.len() as f64 / rays.len() as f64;
                let sprt_factor = if fast && best.len() >= 12 && ratio >= 0.20 {
                    1.0 - 1.0 / SPRT_A
                } else {
                    1.0
                };
                let success = ratio.powi(sample_size as i32) * sprt_factor;
                if success > 0. {
                    let needed = if success >= 1. {
                        1
                    } else {
                        (0.001f64.ln() / (-success).ln_1p()).ceil() as usize
                    };
                    limit = limit.min(needed.max(trials));
                }
                if let Some(prosac) = prosac.as_ref()
                    && let Some(prosac_needed) = prosac.stop_limit(&best, sprt_factor)
                {
                    limit = limit.min(prosac_needed.max(trials));
                }
            }
        }
    }
    if best.len() < 30 || (best.len() as f64 / rays.len() as f64) < 0.2 {
        return Ok(result(
            "rejected",
            "insufficient essential support",
            best,
            None,
            trials,
            0.,
        ));
    }
    if let Some(mut e) = best_e {
        let mut current_err = mean_epipolar_sq(&e, rays, &best);
        for _ in 0..3 {
            let mut improved = false;
            if let Some(refined) = refine_essential_nonlinear(&e, rays, &best, threshold, 15) {
                let good = support_full(&refined, rays, threshold, sin2_threshold, fast);
                if good.len() > best.len() {
                    current_err = mean_epipolar_sq(&refined, rays, &good);
                    best = good;
                    e = refined;
                    improved = true;
                } else if good.len() == best.len() {
                    let err = mean_epipolar_sq(&refined, rays, &good);
                    if err.is_finite() && err < current_err {
                        best = good;
                        e = refined;
                    }
                }
            }
            if !improved {
                if let Some(refined) = essential(rays, &best) {
                    let good = support_full(&refined, rays, threshold, sin2_threshold, fast);
                    if good.len() > best.len() {
                        current_err = mean_epipolar_sq(&refined, rays, &good);
                        best = good;
                        e = refined;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        best_e = Some(e);
    }
    let found = finish_verification(rays, &best, best_e.unwrap(), trials)?;
    if let Some(e) = initial_pose.and_then(pose_essential) {
        let initial_support = support_full(&e, rays, threshold, sin2_threshold, fast);
        if initial_support.len() >= 30 && initial_support.len() as f64 / rays.len() as f64 >= 0.2 {
            let kept = finish_verification(rays, &initial_support, e, trials)?;
            if kept.label == "valid_translation"
                && (found.label != "valid_translation" || kept.inliers.len() > found.inliers.len())
            {
                return Ok(kept);
            }
        }
    }
    Ok(found)
}
fn finish_verification(
    rays: &[(Vector3<f64>, Vector3<f64>)],
    best: &[usize],
    e: Matrix3<f64>,
    trials: usize,
) -> Result<Verification> {
    let threshold = 0.15f64.to_radians();
    let result = |label: &str, reason: &str, inliers, pose, trials, parallax| Verification {
        label: label.into(),
        reason: reason.into(),
        inliers,
        pose,
        trials,
        median_parallax_degrees: parallax,
    };
    let mut candidates = Vec::new();
    for pose in decompose(e) {
        let mut points = Vec::new();
        let mut good = Vec::new();
        let mut angles = Vec::new();
        for &i in best {
            let (a, b) = rays[i];
            if let Some(p) = triangulate(a, b, &pose, 0.1f64.to_radians()) {
                let ea = p.normalize().dot(&a).clamp(-1., 1.).acos();
                let eb = pose.transform(p).normalize().dot(&b).clamp(-1., 1.).acos();
                if ea <= threshold * 2. && eb <= threshold * 2. {
                    points.push(p);
                    good.push(i);
                    angles.push(
                        a.dot(&(pose.rotation.inverse() * b))
                            .clamp(-1., 1.)
                            .acos()
                            .to_degrees(),
                    );
                }
            }
        }
        candidates.push((good, points, angles, pose));
    }
    candidates.sort_by_key(|x| std::cmp::Reverse(x.0.len()));
    let (good, points, mut angles, pose) = candidates.remove(0);
    if good.len() < 30 || good.len() * 5 < best.len() * 4 {
        return Ok(result(
            "degenerate",
            "cheirality/triangulation support insufficient",
            good,
            None,
            trials,
            0.,
        ));
    }
    angles.sort_by(f64::total_cmp);
    let median = angles[angles.len() / 2];
    if median < 1.5 {
        return Ok(result(
            "degenerate",
            "median parallax below 1.5 degrees",
            good,
            Some(pose),
            trials,
            median,
        ));
    }
    let mean = points.iter().sum::<Vector3<f64>>() / points.len() as f64;
    let covariance = points
        .iter()
        .map(|p| (p - mean) * (p - mean).transpose())
        .sum::<Matrix3<f64>>();
    let singular = covariance.svd(false, false).singular_values;
    if singular[2] < singular[1] * 1e-5 {
        return Ok(result(
            "degenerate",
            "planar point support",
            good,
            Some(pose),
            trials,
            median,
        ));
    }
    Ok(result(
        "valid_translation",
        "spherical essential and ray-depth/parallax gates passed",
        good,
        Some(pose),
        trials,
        median,
    ))
}

mod hamilton {
    use nalgebra::UnitQuaternion;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(r: &UnitQuaternion<f64>, s: S) -> Result<S::Ok, S::Error> {
        let q = r.quaternion();
        [q.w, q.i, q.j, q.k].serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<UnitQuaternion<f64>, D::Error> {
        let q = <[f64; 4]>::deserialize(d)?;
        crate::scene::quaternion(q).map_err(serde::de::Error::custom)
    }
}

/// A registration needs 20% of its 2D-3D links as inliers, or 100+ inliers at 10%. With a 0.3 deg
/// gate a wrong pose collects essentially no chance inliers, and associations grow noisy once many
/// pairs link a camera, so 200+ inliers at 15-19% were being rejected: on CAM_0022_D (183 frames,
/// sky masked) the ratio-only rule stalled registration 51 times (1900 s), this rule 0 times (432 s)
/// with the same poses (0.035 step median difference, pose check 0 broken pairs either way).
fn absolute_supported(inliers: usize, links: usize) -> bool {
    let ratio = inliers as f64 / links.max(1) as f64;
    inliers >= 12 && (ratio >= 0.2 || (inliers >= 100 && ratio >= 0.1))
}
fn absolute_inliers(p: &Pose, c: &[(Vector3<f64>, Vector3<f64>)], threshold: f64) -> Vec<usize> {
    c.iter()
        .enumerate()
        .filter_map(|(i, (b, x))| {
            let ray = p.transform(*x);
            (ray.norm() > 1e-9 && ray.normalize().dot(b) > threshold.cos()).then_some(i)
        })
        .collect()
}
/// Three-point calibrated P3P on unit bearings, including the back hemisphere.
pub fn absolute(
    c: &[(Vector3<f64>, Vector3<f64>)],
    seed: u64,
) -> Result<Option<(Pose, Vec<usize>)>> {
    use cv_core::nalgebra as cv;
    use cv_core::{Pose as CvPose, sample_consensus::Estimator};
    ensure!(
        c.iter()
            .all(|(b, x)| b.iter().chain(x.iter()).all(|v| v.is_finite())
                && (b.norm() - 1.).abs() < 1e-8),
        "invalid absolute bearings"
    );
    if c.len() < 12 {
        return Ok(None);
    }
    let threshold = 0.3f64.to_radians();
    let mut rng = Random(seed.max(1));
    let mut best = Vec::new();
    let mut pose = None;
    let mut limit = 10000usize;
    let mut trial = 0;
    use rayon::prelude::*;
    // Evaluate independent hypotheses in parallel, then replay in sample order.
    // Local refits and adaptive stopping retain the serial solver's decisions.
    let evaluate = |sample: &Vec<usize>| {
        let u = c[sample[1]].1 - c[sample[0]].1;
        let v = c[sample[2]].1 - c[sample[0]].1;
        if u.norm_squared() * v.norm_squared() < 1e-20
            || u.cross(&v).norm_squared() < 1e-12 * u.norm_squared() * v.norm_squared()
        {
            return Vec::new();
        }
        let data = sample.iter().map(|&i| {
            let (b, x) = c[i];
            cv_core::FeatureWorldMatch(
                cv::Unit::new_normalize(cv::Vector3::new(b.x, b.y, b.z)),
                cv_core::WorldPoint(cv::Vector4::new(x.x, x.y, x.z, 1.)),
            )
        });
        let mut solutions = Vec::new();
        for solution in lambda_twist::LambdaTwist::default().estimate(data) {
            let iso = solution.isometry();
            let r = Matrix3::from_fn(|i, j| iso.rotation.matrix()[(i, j)]);
            let t = Vector3::new(
                iso.translation.vector.x,
                iso.translation.vector.y,
                iso.translation.vector.z,
            );
            if !r.iter().chain(t.iter()).all(|v| v.is_finite())
                || (r.determinant() - 1.).abs() > 1e-6
            {
                continue;
            }
            let p = Pose {
                rotation: UnitQuaternion::from_matrix(&r),
                translation: t,
            };
            let good = absolute_inliers(&p, c, threshold);
            solutions.push((p, good));
        }
        solutions
    };
    while trial < limit {
        ensure!(
            !crate::features::STOP.load(std::sync::atomic::Ordering::Relaxed),
            "interrupted"
        );
        let size = if rayon::current_num_threads() == 1 {
            1
        } else {
            256
        };
        let samples: Vec<_> = (0..size.min(limit - trial))
            .map(|_| rng.sample(c.len(), 3))
            .collect();
        let hypotheses: Vec<_> = samples.par_iter().map(evaluate).collect();
        for solutions in hypotheses {
            if trial >= limit {
                break;
            }
            trial += 1;
            for (mut p, mut good) in solutions {
                if good.len() > best.len() && good.len() >= 6 {
                    p = refine_pose(p, c, &good, 15);
                    good = absolute_inliers(&p, c, threshold);
                }
                if good.len() > best.len() {
                    best = good;
                    pose = Some(p);
                    let success = (best.len() as f64 / c.len() as f64).powi(3);
                    if success > 0. {
                        limit = limit
                            .min(if success >= 1. {
                                trial
                            } else {
                                (0.001f64.ln() / (-success).ln_1p()).ceil() as usize
                            })
                            .max(trial);
                    }
                }
            }
        }
    }
    if !absolute_supported(best.len(), c.len()) {
        eprintln!(
            "{}",
            serde_json::json!({"stage":"absolute_rejected","links":c.len(),"best_inliers":best.len(),"trials":trial})
        );
        return Ok(None);
    }
    let p = refine_pose(pose.unwrap(), c, &best, 20);
    best = absolute_inliers(&p, c, threshold);
    if !absolute_supported(best.len(), c.len()) {
        eprintln!(
            "{}",
            serde_json::json!({"stage":"absolute_rejected","links":c.len(),"best_inliers":best.len(),"trials":trial})
        );
        return Ok(None);
    }
    Ok(Some((p, best)))
}

/// Refines an absolute pose directly from a geometric prior (e.g. a rigid-rig partner pose)
/// without global P3P RANSAC, returning a pose only when strict `0.3 deg` inliers confirm it.
pub fn absolute_from_prior(
    c: &[(Vector3<f64>, Vector3<f64>)],
    prior: Pose,
) -> Result<Option<(Pose, Vec<usize>)>> {
    ensure!(
        c.iter()
            .all(|(b, x)| b.iter().chain(x.iter()).all(|v| v.is_finite())
                && (b.norm() - 1.).abs() < 1e-8),
        "invalid absolute bearings"
    );
    if c.len() < 12 {
        return Ok(None);
    }
    let mut pose = prior;
    let mut inliers = absolute_inliers(&pose, c, 2.0f64.to_radians());
    if inliers.len() < 6 {
        inliers = absolute_inliers(&pose, c, 5.0f64.to_radians());
    }
    if inliers.len() < 6 {
        return Ok(None);
    }
    pose = refine_pose(pose, c, &inliers, 20);
    let mid = absolute_inliers(&pose, c, 1.0f64.to_radians());
    if mid.len() >= 6 {
        pose = refine_pose(pose, c, &mid, 15);
    }
    let threshold = 0.3f64.to_radians();
    let mut best = absolute_inliers(&pose, c, threshold);
    if best.len() < 12 {
        return Ok(None);
    }
    pose = refine_pose(pose, c, &best, 20);
    best = absolute_inliers(&pose, c, threshold);
    // A verified geometric prior can ignore noisy global votes as long as >= 24 tight 0.3-deg
    // inliers agree; smaller counts still obey the standard ratio gate.
    if best.len() < 12 || (!absolute_supported(best.len(), c.len()) && best.len() < 24) {
        return Ok(None);
    }
    Ok(Some((pose, best)))
}

fn refine_pose(
    mut pose: Pose,
    c: &[(Vector3<f64>, Vector3<f64>)],
    indices: &[usize],
    iterations: usize,
) -> Pose {
    for _ in 0..iterations {
        let mut h = nalgebra::SMatrix::<f64, 6, 6>::zeros();
        let mut g = nalgebra::SVector::<f64, 6>::zeros();
        let mut cost = 0.;
        let mut valid = true;
        for &i in indices {
            let (b, x) = c[i];
            let Some((r, j, _)) = crate::ba::jacobians(&pose, x, b) else {
                valid = false;
                break;
            };
            let j = nalgebra::SMatrix::<f64, 2, 6>::from_column_slice(j.as_slice());
            h += j.transpose() * j;
            g += j.transpose() * r;
            cost += r.norm_squared();
        }
        if !valid {
            break;
        }
        for i in 0..6 {
            h[(i, i)] += 1e-6;
        }
        let Some(step) = h.cholesky().map(|h| h.solve(&-g)) else {
            break;
        };
        let trial = Pose {
            rotation: UnitQuaternion::from_scaled_axis(step.fixed_rows::<3>(0).into_owned())
                * pose.rotation,
            translation: pose.translation + step.fixed_rows::<3>(3),
        };
        let next = indices
            .iter()
            .map(|&i| {
                crate::ba::jacobians(&trial, c[i].1, c[i].0)
                    .map_or(f64::INFINITY, |(r, _, _)| r.norm_squared())
            })
            .sum::<f64>();
        if next >= cost {
            break;
        }
        pose = trial;
        if step.norm() < 1e-8 {
            break;
        }
    }
    pose
}

fn absolute_inliers_rig(
    p: &Pose,
    c: &[(Vector3<f64>, Vector3<f64>, Vector3<f64>)],
    threshold: f64,
) -> Vec<usize> {
    c.iter()
        .enumerate()
        .filter_map(|(i, (b, offset, x))| {
            let ray = p.transform(*x) - *offset;
            (ray.norm() > 1e-9 && ray.normalize().dot(b) > threshold.cos()).then_some(i)
        })
        .collect()
}

fn refine_pose_rig(
    mut pose: Pose,
    c: &[(Vector3<f64>, Vector3<f64>, Vector3<f64>)],
    indices: &[usize],
    iterations: usize,
) -> Pose {
    for _ in 0..iterations {
        let mut h = nalgebra::SMatrix::<f64, 6, 6>::zeros();
        let mut g = nalgebra::SVector::<f64, 6>::zeros();
        let mut cost = 0.;
        let mut valid = true;
        for &i in indices {
            let (b, offset, x) = c[i];
            let Some((r, j, _)) = crate::ba::jacobians_with_offset(&pose, x, b, offset) else {
                valid = false;
                break;
            };
            let j = nalgebra::SMatrix::<f64, 2, 6>::from_column_slice(j.as_slice());
            h += j.transpose() * j;
            g += j.transpose() * r;
            cost += r.norm_squared();
        }
        if !valid {
            break;
        }
        for i in 0..6 {
            h[(i, i)] += 1e-6;
        }
        let Some(step) = h.cholesky().map(|h| h.solve(&-g)) else {
            break;
        };
        let trial = Pose {
            rotation: UnitQuaternion::from_scaled_axis(step.fixed_rows::<3>(0).into_owned())
                * pose.rotation,
            translation: pose.translation + step.fixed_rows::<3>(3),
        };
        let next = indices
            .iter()
            .map(|&i| {
                crate::ba::jacobians_with_offset(&trial, c[i].2, c[i].0, c[i].1)
                    .map_or(f64::INFINITY, |(r, _, _)| r.norm_squared())
            })
            .sum::<f64>();
        if next >= cost {
            break;
        }
        pose = trial;
        if step.norm() < 1e-8 {
            break;
        }
    }
    pose
}

/// Three-point P3P over 360-degree body rays with exact non-central sensor-offset scoring and refinement.
/// Each item is `(ray_in_body, sensor_offset_in_body, xyz_world)`.
pub fn absolute_rig(
    c: &[(Vector3<f64>, Vector3<f64>, Vector3<f64>)],
    seed: u64,
) -> Result<Option<(Pose, Vec<usize>)>> {
    use cv_core::nalgebra as cv;
    use cv_core::{Pose as CvPose, sample_consensus::Estimator};
    ensure!(
        c.iter().all(|(b, o, x)| b
            .iter()
            .chain(o.iter())
            .chain(x.iter())
            .all(|v| v.is_finite())
            && (b.norm() - 1.).abs() < 1e-8),
        "invalid absolute rig bearings"
    );
    if c.len() < 12 {
        return Ok(None);
    }
    let has_offset = c.iter().any(|(_, o, _)| o.norm_squared() > 1e-18);
    let threshold = 0.3f64.to_radians();
    let coarse_threshold = 1.0f64.to_radians();
    let mut rng = Random(seed.max(1));
    let mut best = Vec::new();
    let mut pose = None;
    let mut limit = 10000usize;
    let mut trial = 0;
    use rayon::prelude::*;
    let evaluate = |sample: &Vec<usize>| {
        let u = c[sample[1]].2 - c[sample[0]].2;
        let v = c[sample[2]].2 - c[sample[0]].2;
        if u.norm_squared() * v.norm_squared() < 1e-20
            || u.cross(&v).norm_squared() < 1e-12 * u.norm_squared() * v.norm_squared()
        {
            return Vec::new();
        }
        let data = sample.iter().map(|&i| {
            let (b, _, x) = c[i];
            cv_core::FeatureWorldMatch(
                cv::Unit::new_normalize(cv::Vector3::new(b.x, b.y, b.z)),
                cv_core::WorldPoint(cv::Vector4::new(x.x, x.y, x.z, 1.)),
            )
        });
        let mut solutions = Vec::new();
        for solution in lambda_twist::LambdaTwist::default().estimate(data) {
            let iso = solution.isometry();
            let r = Matrix3::from_fn(|i, j| iso.rotation.matrix()[(i, j)]);
            let t = Vector3::new(
                iso.translation.vector.x,
                iso.translation.vector.y,
                iso.translation.vector.z,
            );
            if !r.iter().chain(t.iter()).all(|v| v.is_finite())
                || (r.determinant() - 1.).abs() > 1e-6
            {
                continue;
            }
            let p = Pose {
                rotation: UnitQuaternion::from_matrix(&r),
                translation: t,
            };
            let good = absolute_inliers_rig(
                &p,
                c,
                if has_offset { coarse_threshold } else { threshold },
            );
            solutions.push((p, good));
        }
        solutions
    };
    while trial < limit {
        ensure!(
            !crate::features::STOP.load(std::sync::atomic::Ordering::Relaxed),
            "interrupted"
        );
        let size = if rayon::current_num_threads() == 1 { 1 } else { 256 };
        let samples: Vec<_> = (0..size.min(limit - trial))
            .map(|_| rng.sample(c.len(), 3))
            .collect();
        let hypotheses: Vec<_> = samples.par_iter().map(evaluate).collect();
        for solutions in hypotheses {
            if trial >= limit {
                break;
            }
            trial += 1;
            for (mut p, mut good) in solutions {
                if good.len() > best.len() && good.len() >= 6 {
                    p = refine_pose_rig(p, c, &good, 15);
                    good = absolute_inliers_rig(&p, c, threshold);
                    if has_offset && good.len() > best.len() && good.len() >= 6 {
                        p = refine_pose_rig(p, c, &good, 10);
                        good = absolute_inliers_rig(&p, c, threshold);
                    }
                } else if has_offset {
                    continue;
                }
                if good.len() > best.len() {
                    best = good;
                    pose = Some(p);
                    let success = (best.len() as f64 / c.len() as f64).powi(3);
                    if success > 0. {
                        limit = limit
                            .min(if success >= 1. {
                                trial
                            } else {
                                (0.001f64.ln() / (-success).ln_1p()).ceil() as usize
                            })
                            .max(trial);
                    }
                }
            }
        }
    }
    if !absolute_supported(best.len(), c.len()) {
        return Ok(None);
    }
    let p = refine_pose_rig(pose.unwrap(), c, &best, 20);
    best = absolute_inliers_rig(&p, c, threshold);
    if !absolute_supported(best.len(), c.len()) {
        return Ok(None);
    }
    Ok(Some((p, best)))
}

#[cfg(test)]
mod absolute_gate_tests {
    #[test]
    fn many_inliers_register_despite_noisy_links() {
        use super::absolute_supported;
        assert!(absolute_supported(258, 1308)); // 19.7%: rejected before, 51 stalls on CAM_0022_D
        assert!(absolute_supported(100, 990));
        assert!(!absolute_supported(99, 990)); // below 20% needs 100+ inliers
        assert!(!absolute_supported(150, 1600)); // under 10% stays rejected
        assert!(absolute_supported(12, 60) && !absolute_supported(11, 20));
    }
}

#[cfg(test)]
mod verification_tests {
    use super::*;

    fn synthetic_rays(
        n: usize,
        noise_rad: f64,
        seed: u64,
    ) -> (Vec<(Vector3<f64>, Vector3<f64>)>, Pose) {
        let pose = Pose {
            rotation: UnitQuaternion::from_euler_angles(0.05, -0.11, 0.04),
            translation: Vector3::new(-0.85, 0.12, -0.07),
        };
        let mut rng = Random(seed.max(1));
        let mut next_unit = || {
            let u = (rng.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            2.0 * u - 1.0
        };
        let rays = (0..n)
            .map(|i| {
                let angle = i as f64 * 2.399963229728653;
                let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
                let r = (1.0 - y * y).max(0.0).sqrt();
                let p = Vector3::new(angle.sin() * r, y, angle.cos() * r)
                    * (4.0 + (i % 9) as f64 * 0.4);
                let a = p.normalize();
                let mut b = pose.transform(p).normalize();
                if noise_rad > 0.0 {
                    let tan = crate::ba::tangent(b);
                    let delta = tan.transpose()
                        * nalgebra::Vector2::new(next_unit() * noise_rad, next_unit() * noise_rad);
                    b = (b + delta).normalize();
                }
                (a, b)
            })
            .collect();
        (rays, pose)
    }

    fn translation_angle_deg(a: Vector3<f64>, b: Vector3<f64>) -> f64 {
        a.normalize()
            .dot(&b.normalize())
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    }

    #[test]
    fn initial_pose_prior_converges_fast_and_handles_zero_translation() {
        let (clean_rays, truth) = synthetic_rays(200, 0.0, 7);
        // Exact prior finds all inliers immediately with 0 random trials.
        let exact = verify_guided(&clean_rays, None, 42, Some(&truth)).unwrap();
        assert_eq!(exact.label, "valid_translation");
        assert_eq!(exact.inliers.len(), 200);
        assert_eq!(exact.trials, 0);

        // Slightly noisy prior (~0.25 deg off) with 10% outliers snaps via LO-RANSAC in minimal trials.
        let mut noisy_outliers = clean_rays.clone();
        for i in 0..20 {
            noisy_outliers[i].1 = clean_rays[(i + 73) % 200].1;
        }
        let perturbed_prior = Pose {
            rotation: UnitQuaternion::from_euler_angles(
                0.22f64.to_radians(),
                -0.18f64.to_radians(),
                0.15f64.to_radians(),
            ) * truth.rotation,
            translation: truth.translation + Vector3::new(0.003, -0.004, 0.002),
        };
        let guided = verify_guided(&noisy_outliers, None, 42, Some(&perturbed_prior)).unwrap();
        assert_eq!(guided.label, "valid_translation");
        assert!(guided.inliers.len() >= 178);
        assert!(guided.trials <= 20, "expected minimal trials, got {}", guided.trials);

        // World-to-camera relative_pose composition matches verify_guided convention.
        let pa = Pose {
            rotation: UnitQuaternion::from_euler_angles(0.2, -0.3, 0.15),
            translation: Vector3::new(1.2, -0.5, 0.8),
        };
        let pb = Pose {
            rotation: UnitQuaternion::from_euler_angles(-0.15, 0.25, -0.1),
            translation: Vector3::new(0.4, -0.2, 1.3),
        };
        let rel = relative_pose(&pa, &pb).expect("non-zero relative pose");
        assert!(relative_pose(&pa, &pa).is_none(), "zero baseline must return None");
        let world_rays: Vec<_> = (0..160)
            .map(|i| {
                let angle = i as f64 * 2.399963229728653;
                let y = 1.0 - 2.0 * (i as f64 + 0.5) / 160.0;
                let r = (1.0 - y * y).max(0.0).sqrt();
                let x = Vector3::new(angle.sin() * r, y, angle.cos() * r)
                    * (5.0 + (i % 7) as f64 * 0.5);
                (pa.transform(x).normalize(), pb.transform(x).normalize())
            })
            .collect();
        let composed = verify_guided(&world_rays, None, 99, Some(&rel)).unwrap();
        assert_eq!(composed.label, "valid_translation");
        assert_eq!(composed.trials, 0);
        assert_eq!(composed.inliers.len(), 160);
        let recovered = composed.pose.unwrap();
        assert!(recovered.rotation.angle_to(&rel.rotation).to_degrees() < 0.05);
        assert!(translation_angle_deg(recovered.translation, rel.translation) < 0.1);

        // Zero-translation prior must never produce NaN or fail verification.
        let zero_prior = Pose {
            rotation: truth.rotation,
            translation: Vector3::zeros(),
        };
        let safe = verify_guided(&noisy_outliers, None, 42, Some(&zero_prior)).unwrap();
        assert_eq!(safe.label, "valid_translation");
        assert!(safe.inliers.len() >= 175);
    }

    #[test]
    fn prosac_converges_faster_than_uniform_ransac() {
        // 20% true inliers (50 / 250) scattered across indices, ranked higher by confidence.
        let (clean, truth) = synthetic_rays(250, 0.0, 19);
        let mut rays = clean.clone();
        let mut conf = vec![0.0f32; 250];
        let mut inlier_rank = 0usize;
        let mut outlier_rank = 0usize;
        for i in 0..250 {
            if i % 5 == 0 {
                conf[i] = 0.98 - (inlier_rank as f32) * 0.004;
                inlier_rank += 1;
            } else {
                rays[i].1 = clean[(i + 97) % 250].1;
                conf[i] = 0.55 - (outlier_rank as f32) * 0.002;
                outlier_rank += 1;
            }
        }
        let uniform = verify(&rays, 42).unwrap();
        let prosac = verify_guided(&rays, Some(&conf), 42, None).unwrap();
        assert_eq!(uniform.label, "valid_translation");
        assert_eq!(prosac.label, "valid_translation");
        assert!(prosac.inliers.len() >= 48);
        assert!(
            prosac.trials * 10 < uniform.trials,
            "expected PROSAC ({} trials) to converge far faster than uniform RANSAC ({} trials)",
            prosac.trials,
            uniform.trials
        );
        let p = prosac.pose.unwrap();
        assert!(p.rotation.angle_to(&truth.rotation).to_degrees() < 0.1);
        assert!(translation_angle_deg(p.translation, truth.translation) < 0.25);
    }

    #[test]
    fn lo_ransac_improves_noisy_pose_accuracy() {
        let (clean, truth) = synthetic_rays(200, 0.05f64.to_radians(), 123);
        let mut rays = clean.clone();
        for i in 0..40 {
            rays[i].1 = clean[(i + 71) % 200].1;
        }
        let inlier_indices: Vec<usize> = (40..200).collect();
        let perturbed = Pose {
            rotation: UnitQuaternion::from_euler_angles(
                0.08f64.to_radians(),
                -0.07f64.to_radians(),
                0.06f64.to_radians(),
            ) * truth.rotation,
            translation: truth.translation + Vector3::new(0.004, -0.003, 0.003),
        };
        let initial_e = pose_essential(&perturbed).unwrap();
        let err_before = mean_epipolar_sq(&initial_e, &rays, &inlier_indices);
        let refined_e = refine_essential_nonlinear(
            &initial_e,
            &rays,
            &inlier_indices,
            0.15f64.to_radians(),
            15,
        )
        .unwrap();
        let err_after = mean_epipolar_sq(&refined_e, &rays, &inlier_indices);
        assert!(
            err_after < err_before * 0.5,
            "expected nonlinear LO refinement to slash epipolar error: {err_before} -> {err_after}"
        );

        let before_pose = finish_verification(&rays, &inlier_indices, initial_e, 1)
            .unwrap()
            .pose
            .unwrap();
        let after_pose = finish_verification(&rays, &inlier_indices, refined_e, 1)
            .unwrap()
            .pose
            .unwrap();
        let rot_before = before_pose.rotation.angle_to(&truth.rotation).to_degrees();
        let rot_after = after_pose.rotation.angle_to(&truth.rotation).to_degrees();
        let trans_before = translation_angle_deg(before_pose.translation, truth.translation);
        let trans_after = translation_angle_deg(after_pose.translation, truth.translation);
        assert!(
            rot_after < rot_before && rot_after < 0.05,
            "rotation error should shrink: {rot_before:.4} -> {rot_after:.4} deg"
        );
        assert!(
            trans_after < trans_before && trans_after < 0.25,
            "translation error should shrink: {trans_before:.4} -> {trans_after:.4} deg"
        );

        // Full verify() on noisy correspondences recovers tight pose via LO-RANSAC.
        let verified = verify(&rays, 42).unwrap();
        assert_eq!(verified.label, "valid_translation");
        assert!(verified.inliers.len() >= 150);
        let p = verified.pose.unwrap();
        assert!(p.rotation.angle_to(&truth.rotation).to_degrees() < 0.05);
        assert!(translation_angle_deg(p.translation, truth.translation) < 0.25);
    }

    #[test]
    fn fast_scoring_and_sprt_match_exact_inliers_without_false_rejects() {
        let (clean, truth) = synthetic_rays(200, 0.04f64.to_radians(), 321);
        let threshold = 0.15f64.to_radians();
        let e = pose_essential(&truth).unwrap();
        // Verify fast squared epipolar decision matches exact epipolar() bit-for-bit on all rays
        // (including shifted outlier pairs and near-epipole rays).
        for i in 0..clean.len() {
            let (a, b) = clean[i];
            assert_eq!(
                epipolar_within(&e, a, b, threshold),
                epipolar(&e, a, b) <= threshold
            );
            let b_out = clean[(i + 57) % clean.len()].1;
            assert_eq!(
                epipolar_within(&e, a, b_out, threshold),
                epipolar(&e, a, b_out) <= threshold
            );
        }
        assert!(!epipolar_within(&Matrix3::zeros(), clean[0].0, clean[0].1, threshold));

        // Compare fast (branch-and-bound + SPRT) vs exact (fast = false) across inlier ratios.
        for outlier_count in [40usize, 100, 145] {
            let mut rays = clean.clone();
            for i in 0..outlier_count {
                rays[i].1 = clean[(i + 67) % 200].1;
            }
            let exact = verify_impl(&rays, None, 42, true, false, None, None).unwrap();
            let fast = verify_impl(&rays, None, 42, true, true, None, None).unwrap();
            assert_eq!(exact.label, "valid_translation");
            assert_eq!(fast.label, "valid_translation");
            let expected_inliers = 200 - outlier_count;
            assert!(
                fast.inliers.len() + 3 >= exact.inliers.len()
                    && fast.inliers.len() * 10 >= expected_inliers * 9,
                "outlier_count={outlier_count}: fast={} exact={}",
                fast.inliers.len(),
                exact.inliers.len()
            );
            let p_fast = fast.pose.unwrap();
            assert!(p_fast.rotation.angle_to(&truth.rotation).to_degrees() < 0.1);
            assert!(translation_angle_deg(p_fast.translation, truth.translation) < 0.5);
        }
    }
}
