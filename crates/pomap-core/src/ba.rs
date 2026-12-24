// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/ba.rs (f4d9086); see NOTICE.
//! f64 robust LM with point Schur elimination and a seven-DOF gauge removal.
use crate::{geometry::Pose, model::Model};
use anyhow::{Context, Result, ensure};
use nalgebra::{DMatrix, DVector, Matrix2x3, Matrix3, UnitQuaternion, Vector2, Vector3};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
pub fn tangent(b: Vector3<f64>) -> Matrix2x3<f64> {
    let axis = if b.x.abs() < 0.8 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let e = b.cross(&axis).normalize();
    let f = b.cross(&e);
    Matrix2x3::from_rows(&[e.transpose(), f.transpose()])
}
pub fn skew(v: Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0., -v.z, v.y, v.z, 0., -v.x, -v.y, v.x, 0.)
}
pub fn jacobians(
    pose: &Pose,
    point: Vector3<f64>,
    measured: Vector3<f64>,
) -> Option<(Vector2<f64>, DMatrix<f64>, Matrix2x3<f64>)> {
    jacobians_with_offset(pose, point, measured, Vector3::zeros())
}
pub fn jacobians_with_offset(
    pose: &Pose,
    point: Vector3<f64>,
    measured: Vector3<f64>,
    sensor_offset: Vector3<f64>,
) -> Option<(Vector2<f64>, DMatrix<f64>, Matrix2x3<f64>)> {
    let (residual, camera, jp) = jacobians_fixed_offset(pose, point, measured, sensor_offset)?;
    Some((residual, DMatrix::from_column_slice(2, 6, camera.as_slice()), jp))
}
type Matrix2x6 = nalgebra::SMatrix<f64, 2, 6>;
/// `jacobians` on the stack: same arithmetic, no allocation.
fn jacobians_fixed_offset(
    pose: &Pose,
    point: Vector3<f64>,
    measured: Vector3<f64>,
    sensor_offset: Vector3<f64>,
) -> Option<(Vector2<f64>, Matrix2x6, Matrix2x3<f64>)> {
    let rotated = pose.rotation * point;
    let x = rotated + pose.translation - sensor_offset;
    let norm = x.norm();
    if norm < 1e-10 || x.dot(&measured) <= 0. || !norm.is_finite() {
        return None;
    }
    let u = x / norm;
    let t = tangent(measured);
    let residual = t * (u - measured);
    let j = t * (Matrix3::identity() - u * u.transpose()) / norm;
    let jr = j * -skew(rotated);
    let mut camera = Matrix2x6::zeros();
    camera.fixed_view_mut::<2, 3>(0, 0).copy_from(&jr);
    camera.fixed_view_mut::<2, 3>(0, 3).copy_from(&j);
    Some((
        residual,
        camera,
        j * pose.rotation.to_rotation_matrix().matrix(),
    ))
}
/// How a point misses a ray and the derivative by the point, without memory of its own.
pub(crate) fn point_jacobian(pose: &Pose, point: Vector3<f64>, measured: Vector3<f64>, sensor_offset: Vector3<f64>) -> Option<(Vector2<f64>, Matrix2x3<f64>)> {
    jacobians_fixed_offset(pose, point, measured, sensor_offset).map(|(residual, _, jp)| (residual, jp))
}
/// The residual of [`point_jacobian`] alone.
pub(crate) fn residual(pose: &Pose, point: Vector3<f64>, measured: Vector3<f64>, sensor_offset: Vector3<f64>) -> Option<Vector2<f64>> {
    let x = pose.rotation * point + pose.translation - sensor_offset;
    let norm = x.norm();
    if norm < 1e-10 || x.dot(&measured) <= 0. || !norm.is_finite() {
        return None;
    }
    Some(tangent(measured) * (x / norm - measured))
}
fn cost(r: f64) -> f64 {
    let h = 0.003;
    if r <= h {
        0.5 * r * r
    } else {
        h * (r - 0.5 * h)
    }
}
pub fn objective(model: &Model) -> f64 {
    objective_with_offsets(model, &BTreeMap::new())
}
pub fn objective_scene(model: &Model, scene: &crate::scene::Scene) -> Result<f64> {
    let offsets = sensor_offsets(scene)?;
    Ok(objective_with_offsets(model, &offsets))
}
fn sensor_offsets(scene: &crate::scene::Scene) -> Result<BTreeMap<u32, Vector3<f64>>> {
    scene
        .sensors
        .iter()
        .map(|s| Ok((s.id, s.translation()?)))
        .collect()
}
fn objective_with_offsets(model: &Model, offsets: &BTreeMap<u32, Vector3<f64>>) -> f64 {
    // Per-observation costs into one flat array in parallel, then summed in observation order,
    // so the total does not depend on the worker count.
    let mut costs: Vec<Option<f64>> = vec![None; model.points.iter().map(|p| p.observations.len()).sum()];
    let slices = for_points(&model.points, &mut costs);
    model.points.par_iter().zip(slices).for_each(|(p, out)| {
        for (o, cost_out) in p.observations.iter().zip(out.iter_mut()) {
            if let Some(pose) = model.poses.get(&o.body) {
                let offset = offsets.get(&o.sensor).copied().unwrap_or_else(Vector3::zeros);
                *cost_out = Some(jacobians_fixed_offset(pose, p.xyz, o.ray, offset).map_or(f64::INFINITY, |(r, _, _)| cost(r.norm())));
            }
        }
    });
    // Observations of unknown bodies were skipped, as before.
    costs.into_iter().flatten().sum()
}
/// Differs from POMap: an adjustment ends once a step lowers the error by less than this share of
/// it. Before, all steps allowed were taken while the error fell in its ninth digit: on 199 photos
/// more than half of the time without a gain (2026-12-23).
pub(crate) const SETTLED: f64 = 1e-6;
#[derive(Serialize, Clone, Debug)]
pub struct Iteration {
    pub iteration: usize,
    pub before: f64,
    pub trial: f64,
    pub damping: f64,
    pub accepted: bool,
}
#[derive(Default)]
struct PointBlock {
    inverse: Matrix3<f64>,
    gradient: Vector3<f64>,
    cross: Vec<(usize, CrossBlock)>,
}
/// What a step of an adjustment moves in a model. A step is tried on the model itself and taken
/// back if it does not help: a copy of the model would copy the observations of all points too.
struct Moved {
    poses: BTreeMap<u32, Pose>,
    points: Vec<Vector3<f64>>,
}
impl Moved {
    fn of(model: &Model) -> Self {
        Self { poses: model.poses.clone(), points: model.points.par_iter().map(|p| p.xyz).collect() }
    }
    fn restore(self, model: &mut Model) {
        model.poses = self.poses;
        model.points.par_iter_mut().zip(self.points).for_each(|(p, xyz)| p.xyz = xyz);
    }
}
/// The points move by what the cameras' `step` leaves of their own gradients.
fn move_points(model: &mut Model, blocks: &[PointBlock], step: &DVector<f64>) {
    model.points.par_iter_mut().zip(blocks).for_each(|(p, b)| {
        let mut gradient = b.gradient;
        for (offset, cross) in &b.cross {
            gradient += cross.tr_mul(step.rows(*offset, cross.nrows()));
        }
        p.xyz -= b.inverse * gradient;
    });
}
/// Splits `all` into a slice for the observations of every point.
fn for_points<'a, T>(points: &[crate::model::Point], all: &'a mut [T]) -> Vec<&'a mut [T]> {
    let mut rest = all;
    points
        .iter()
        .map(|p| {
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(p.observations.len());
            rest = tail;
            head
        })
        .collect()
}
/// A camera (or calibration) x point block, at most 6 x 3, stored inline: the Schur elimination
/// walks these for every point and camera row, and separate heap matrices cost cache misses.
#[derive(Clone, Copy)]
struct CrossBlock {
    rows: usize,
    m: nalgebra::SMatrix<f64, 6, 3>,
}
impl CrossBlock {
    fn from_fn(rows: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        assert!(rows <= 6, "camera block wider than 6");
        Self { rows, m: nalgebra::SMatrix::from_fn(|r, c| if r < rows { f(r, c) } else { 0. }) }
    }
    fn nrows(&self) -> usize { self.rows }
    /// `self^T x` for the block's rows of `x`, summed in row order like nalgebra's dynamic gemv.
    fn tr_mul(&self, x: nalgebra::DVectorView<f64>) -> Vector3<f64> {
        let mut y = Vector3::zeros();
        for t in 0..3 {
            let mut v = self.m[(0, t)] * x[0];
            for i in 1..self.rows { v += self.m[(i, t)] * x[i]; }
            y[t] = v;
        }
        y
    }
    #[cfg(test)]
    fn to_dmatrix(self) -> DMatrix<f64> { DMatrix::from_fn(self.rows, 3, |r, c| self.m[(r, c)]) }
}
impl std::ops::Index<(usize, usize)> for CrossBlock {
    type Output = f64;
    #[inline]
    fn index(&self, index: (usize, usize)) -> &f64 { &self.m[index] }
}
/// Schur elimination of one point block: the serial oracle for the parallel solver test.
#[cfg(test)]
fn eliminate(
    a: &mut DMatrix<f64>,
    rhs: &mut DVector<f64>,
    inverse: Matrix3<f64>,
    gradient: Vector3<f64>,
    cross: &[(usize, CrossBlock)],
) {
    let cross: Vec<(usize, DMatrix<f64>)> = cross.iter().map(|(o, b)| (*o, b.to_dmatrix())).collect();
    for (offset, b) in &cross {
        let correction = b * inverse * gradient;
        for i in 0..b.nrows() {
            rhs[offset + i] += correction[i];
        }
        for (other, c) in &cross {
            let block = b * inverse * c.transpose();
            for i in 0..b.nrows() {
                for j in 0..c.nrows() {
                    a[(offset + i, other + j)] -= block[(i, j)];
                }
            }
        }
    }
}
pub(crate) use crate::solver::spd_solve;
/// The members of each camera row block, in point order: counted, then filled, in flat arrays. They
/// follow from the observations, so all iterations of an adjustment share them.
struct RowBlocks {
    count: Vec<u32>,
    start: Vec<usize>,
    /// Point, and which of its cross blocks.
    members: Vec<(u32, u8)>,
}
impl RowBlocks {
    fn of(blocks: &[PointBlock], dimension: usize) -> Self {
        let mut count = vec![0u32; dimension];
        for block in blocks {
            for (offset, _) in &block.cross { count[*offset] += 1; }
        }
        let mut start = vec![0usize; dimension + 1];
        for o in 0..dimension { start[o + 1] = start[o] + count[o] as usize; }
        let mut fill = start.clone();
        let mut members = vec![(0u32, 0u8); start[dimension]];
        for (point, block) in blocks.iter().enumerate() {
            for (cross, (offset, _)) in block.cross.iter().enumerate() {
                members[fill[*offset]] = (point as u32, cross as u8);
                fill[*offset] += 1;
            }
        }
        Self { count, start, members }
    }
}
// Each worker owns a range of one camera's rows, so no locks or floating-point reductions are needed.
/// Differs from POMap: only the block lower triangle of `a` is eliminated, about half the work.
/// `spd_solve` never reads above the diagonal, so the step keeps the same bits; the blocks above
/// the diagonal are left as assembled and must not be used.
fn eliminate_parallel(a: &mut DMatrix<f64>, rhs: &mut DVector<f64>, blocks: &[PointBlock], RowBlocks { count, start, members }: &RowBlocks) {
    let dimension = a.ncols();
    // One task per row block; a block with many more members (the shared calibration rows see
    // every point) is split by column ranges, so it does not set the critical path. Each element
    // of `a` still belongs to one task and receives its terms in point order. Columns end at the
    // block's own diagonal.
    let rows: Vec<usize> = (0..dimension).filter(|&o| count[o] > 0).collect();
    let average = start[dimension] / rows.len().max(1);
    let mut tasks = Vec::new();
    for &offset in &rows {
        let (point, cross) = members[start[offset]];
        let end = offset + blocks[point as usize].cross[cross as usize].1.nrows();
        let pieces = (count[offset] as usize / average.max(1)).clamp(1, 8);
        for piece in 0..pieces {
            tasks.push((offset, end * piece / pieces, end * (piece + 1) / pieces, piece == 0));
        }
    }
    let updates: Vec<_> = tasks
        .par_iter()
        .map(|&(offset, lo, hi, with_rhs)| {
            let members = &members[start[offset]..start[offset + 1]];
            let n = blocks[members[0].0 as usize].cross[members[0].1 as usize].1.nrows();
            assert!(n <= 6, "camera block wider than 6");
            let mut row = a.view((offset, lo), (n, hi - lo)).into_owned();
            let mut right = rhs.rows(offset, n).into_owned();
            // Same point/cross order as eliminate(), including the 5-DOF gauge camera, and the
            // same k = 0, 1, 2 order in every small product; plain slices and fixed bounds
            // instead of checked dynamic indexing in the innermost loop.
            let cells = row.as_mut_slice();
            let right_slice = right.as_mut_slice();
            match n {
                6 => schur_rows::<6>(blocks, members, lo, hi, with_rhs, cells, right_slice),
                5 => schur_rows::<5>(blocks, members, lo, hi, with_rhs, cells, right_slice),
                4 => schur_rows::<4>(blocks, members, lo, hi, with_rhs, cells, right_slice),
                3 => schur_rows::<3>(blocks, members, lo, hi, with_rhs, cells, right_slice),
                2 => schur_rows::<2>(blocks, members, lo, hi, with_rhs, cells, right_slice),
                _ => schur_rows::<1>(blocks, members, lo, hi, with_rhs, cells, right_slice),
            }
            (offset, lo, row, with_rhs.then_some(right))
        })
        .collect();
    for (offset, lo, row, right) in updates {
        a.view_mut((offset, lo), (row.nrows(), row.ncols())).copy_from(&row);
        if let Some(right) = right {
            rhs.rows_mut(offset, right.len()).copy_from(&right);
        }
    }
}
/// The Schur terms of `members` for one `N`-row camera block over columns `lo..hi` (`cells` is
/// that column range, column-major) and, when `with_rhs`, its right-hand side. Same point/cross
/// order as eliminate(), including the 5-DOF gauge camera, and the same k = 0, 1, 2 order in
/// every small product; fixed bounds let the compiler vectorize the innermost loop.
fn schur_rows<const N: usize>(blocks: &[PointBlock], members: &[(u32, u8)], lo: usize, hi: usize,
    with_rhs: bool, cells: &mut [f64], right: &mut [f64]) {
    let mut bi = [[0f64; 3]; N];
    for &(point, cross) in members {
        let block = &blocks[point as usize];
        let b = &block.cross[cross as usize].1.m;
        let (inv, g) = (&block.inverse, &block.gradient);
        for (i, row) in bi.iter_mut().enumerate() {
            for t in 0..3 {
                row[t] = b[(i, 0)] * inv[(0, t)] + b[(i, 1)] * inv[(1, t)] + b[(i, 2)] * inv[(2, t)];
            }
            if with_rhs {
                right[i] += row[0] * g[0] + row[1] * g[1] + row[2] * g[2];
            }
        }
        for (other, c) in &block.cross {
            if *other >= hi { continue; }
            for j in 0..c.rows {
                let column = other + j;
                if column < lo || column >= hi { continue; }
                let (c0, c1, c2) = (c.m[(j, 0)], c.m[(j, 1)], c.m[(j, 2)]);
                let cells: &mut [f64; N] = (&mut cells[(column - lo) * N..(column - lo + 1) * N]).try_into().unwrap();
                for i in 0..N {
                    cells[i] -= bi[i][0] * c0 + bi[i][1] * c1 + bi[i][2] * c2;
                }
            }
        }
    }
}
/// One observation's weighted camera Jacobian (as `weight * J^T`, n x 2) and residual.
#[derive(Clone, Copy, Default)]
struct AngularTerm {
    camera: Option<(usize, usize)>,
    wjt: nalgebra::SMatrix<f64, 6, 2>,
    r: Vector2<f64>,
    j: Matrix2x6,
}
/// Normal equations of the angular BA: point blocks in point order; `a` and `rhs` receive the
/// camera blocks. Each camera block receives its observations' terms in point order, as the
/// serial accumulation did, so cameras are summed in parallel and the result is bit-identical.
/// `terms` and `blocks` keep their memory from one iteration to the next.
#[allow(clippy::too_many_arguments)]
fn assemble_angular(model: &Model, offsets: &BTreeMap<u32, Vector3<f64>>, layout: &BTreeMap<u32, (usize, usize)>, second_basis: nalgebra::Matrix3x2<f64>,
    lambda: f64, a: &mut DMatrix<f64>, rhs: &mut DVector<f64>, terms: &mut Vec<AngularTerm>, blocks: &mut Vec<PointBlock>) -> Result<()> {
    terms.resize(model.points.iter().map(|p| p.observations.len()).sum(), AngularTerm::default());
    blocks.resize_with(model.points.len(), PointBlock::default);
    let slices = for_points(&model.points, terms);
    model.points.par_iter().zip(slices).zip(blocks).try_for_each(|((p, out), PointBlock { inverse, gradient, cross })| -> Result<()> {
        let mut c = Matrix3::zeros();
        *gradient = Vector3::zeros();
        cross.clear();
        cross.reserve_exact(p.observations.len());
        for (o, slot) in p.observations.iter().zip(out.iter_mut()) {
            *slot = AngularTerm::default();
            let Some(pose) = model.poses.get(&o.body) else { continue };
            let offset = offsets.get(&o.sensor).copied().unwrap_or_else(Vector3::zeros);
            let (r, jc, jp) = jacobians_fixed_offset(pose, p.xyz, o.ray, offset).context("invalid BA observation")?;
            let weight = if r.norm() > 0.003 { 0.003 / r.norm() } else { 1. };
            c += weight * jp.transpose() * jp;
            *gradient += weight * jp.transpose() * r;
            if let Some(&(offset, n)) = layout.get(&o.body) {
                let mut camera = jc;
                if n == 5 {
                    let reduced = jc.fixed_view::<2, 3>(0, 3) * second_basis;
                    camera.fixed_view_mut::<2, 2>(0, 3).copy_from(&reduced);
                    camera.column_mut(5).fill(0.);
                }
                let wjt = weight * camera.transpose();
                let b = wjt * jp;
                *slot = AngularTerm { camera: Some((offset, n)), wjt, r, j: camera };
                cross.push((offset, CrossBlock::from_fn(n, |r, c| b[(r, c)])));
            }
        }
        for i in 0..3 {
            c[(i, i)] += lambda * c[(i, i)].max(1e-8);
        }
        *inverse = c.cholesky().context("singular point block")?.inverse();
        Ok(())
    })?;
    let dimension = a.nrows();
    let mut by_camera = vec![Vec::new(); dimension];
    for (i, t) in terms.iter().enumerate() {
        if let Some((offset, _)) = t.camera { by_camera[offset].push(i as u32); }
    }
    let updates: Vec<_> = by_camera.par_iter().enumerate().filter(|(_, m)| !m.is_empty()).map(|(offset, members)| {
        let n = terms[members[0] as usize].camera.unwrap().1;
        let mut block = [[0f64; 6]; 6];
        let mut right = [0f64; 6];
        for &i in members {
            let t = &terms[i as usize];
            // (weight J^T) J and (weight J^T) r, each a two-term sum in row order.
            for r in 0..n {
                for c in 0..n {
                    block[r][c] += t.wjt[(r, 0)] * t.j[(0, c)] + t.wjt[(r, 1)] * t.j[(1, c)];
                }
                right[r] -= t.wjt[(r, 0)] * t.r[0] + t.wjt[(r, 1)] * t.r[1];
            }
        }
        (offset, n, block, right)
    }).collect();
    for (offset, n, block, right) in updates {
        for r in 0..n {
            rhs[offset + r] += right[r];
            for c in 0..n {
                a[(offset + r, offset + c)] += block[r][c];
            }
        }
    }
    Ok(())
}
pub fn optimize(
    model: &mut Model,
    active: &BTreeSet<u32>,
    iterations: usize,
) -> Result<Vec<Iteration>> {
    optimize_with_offsets(model, &BTreeMap::new(), active, iterations)
}
pub fn optimize_scene(
    model: &mut Model,
    scene: &crate::scene::Scene,
    active: &BTreeSet<u32>,
    iterations: usize,
) -> Result<Vec<Iteration>> {
    let offsets = if scene.is_rig() {
        sensor_offsets(scene)?
    } else {
        BTreeMap::new()
    };
    optimize_with_offsets(model, &offsets, active, iterations)
}
fn optimize_with_offsets(
    model: &mut Model,
    offsets: &BTreeMap<u32, Vector3<f64>>,
    active: &BTreeSet<u32>,
    iterations: usize,
) -> Result<Vec<Iteration>> {
    ensure!(
        model.poses.len() <= crate::scene::MAX_BODIES
            && model.poses.contains_key(&model.first)
            && model.poses.contains_key(&model.second),
        "invalid BA gauge"
    );
    ensure!(
        (model.poses[&model.second].translation.norm() - 1.).abs() < 1e-8,
        "initial baseline must be unit scale"
    );
    ensure!(
        model.first != model.second
            && model.poses[&model.first].translation.norm() < 1e-9
            && model.poses[&model.first].rotation.angle() < 1e-9,
        "first gauge pose must be identity"
    );
    model.points.par_iter().try_for_each(|p| {
        ensure!(
            p.xyz.iter().all(|x| x.is_finite()) && p.observations.len() >= 2,
            "invalid BA point"
        );
        for (i, o) in p.observations.iter().enumerate() {
            ensure!(
                model.poses.contains_key(&o.body)
                    && p.observations[..i].iter().all(|before| before.body != o.body)
                    && o.ray.iter().all(|x| x.is_finite())
                    && (o.ray.norm() - 1.).abs() < 1e-8,
                "invalid or conflicting BA track"
            );
        }
        Ok(())
    })?;
    let mut owned: Vec<_> = model.points.iter().flat_map(|p| &p.observations).map(|o| (o.body, o.sensor, o.feature)).collect();
    owned.par_sort_unstable();
    ensure!(owned.par_windows(2).all(|two| two[0] != two[1]), "invalid or conflicting BA track");
    let mut layout = BTreeMap::new();
    let mut dimension = 0;
    for &id in model.poses.keys() {
        if id == model.first || !active.contains(&id) {
            continue;
        }
        let n = if id == model.second { 5 } else { 6 };
        layout.insert(id, (dimension, n));
        dimension += n;
    }
    ensure!(
        dimension <= 6 * (crate::scene::MAX_BODIES - 1) - 1,
        "resource: dense reduced camera ceiling"
    );
    if dimension == 0 || model.points.is_empty() {
        return Ok(vec![]);
    }
    let mut lambda = 1e-3;
    let mut history = Vec::new();
    let mut current = objective_with_offsets(model, offsets);
    ensure!(current.is_finite(), "invalid initial BA depth/state");
    let (mut terms, mut blocks, mut rows) = (Vec::new(), Vec::new(), None);
    for iteration in 0..iterations {
        // Added to POMap: a sign of life, and the moment a caller can ask to stop.
        eprintln!("{}", serde_json::json!({"stage":"ba_iteration","iteration":iteration,"of":iterations}));
        ensure!(
            !crate::features::STOP.load(std::sync::atomic::Ordering::Relaxed),
            "interrupted"
        );
        let mut a = DMatrix::<f64>::zeros(dimension, dimension);
        let mut rhs = DVector::<f64>::zeros(dimension);
        let second_basis = tangent(model.poses[&model.second].translation.normalize()).transpose();
        assemble_angular(model, offsets, &layout, second_basis, lambda, &mut a, &mut rhs, &mut terms, &mut blocks)?;
        for i in 0..dimension {
            a[(i, i)] += lambda * a[(i, i)].max(1e-8);
        }
        eliminate_parallel(&mut a, &mut rhs, &blocks, rows.get_or_insert_with(|| RowBlocks::of(&blocks, dimension)));
        let Some(step) = spd_solve(a, &rhs) else {
            lambda *= 10.;
            if lambda > 1e12 {
                break;
            }
            continue;
        };
        if !step.iter().all(|v| v.is_finite()) {
            lambda *= 10.;
            continue;
        }
        let before = Moved::of(model);
        for (&id, &(offset, n)) in &layout {
            let pose = model.poses.get_mut(&id).unwrap();
            let omega = Vector3::new(step[offset], step[offset + 1], step[offset + 2]);
            pose.rotation = UnitQuaternion::from_scaled_axis(omega) * pose.rotation;
            if n == 5 {
                pose.translation = (pose.translation
                    + second_basis * Vector2::new(step[offset + 3], step[offset + 4]))
                .normalize();
            } else {
                pose.translation +=
                    Vector3::new(step[offset + 3], step[offset + 4], step[offset + 5]);
            }
        }
        move_points(model, &blocks, &step);
        let trial = objective_with_offsets(model, offsets);
        let accepted = trial.is_finite() && trial < current;
        history.push(Iteration {
            iteration,
            before: current,
            trial: if trial.is_finite() { trial } else { f64::MAX },
            damping: lambda,
            accepted,
        });
        if accepted {
            let improvement = current - trial;
            current = trial;
            lambda = (lambda / 3.).max(1e-12);
            if improvement < 1e-12f64.max(SETTLED * current) || step.norm() < 1e-9 {
                break;
            }
        } else {
            before.restore(model);
            lambda *= 10.;
            if lambda > 1e12 {
                break;
            }
        }
    }
    Ok(history)
}

#[cfg(test)]
mod parallel_tests {
    #[test]
    fn spd_solve_matches_reference_cholesky_and_rejects_indefinite() {
        use nalgebra::{DMatrix, DVector};
        let n = 300;
        let m = DMatrix::<f64>::from_fn(n, n, |i, j| (((i * 7919 + j * 104729) % 1000) as f64 / 1000.) - 0.5);
        let a = &m * m.transpose() + DMatrix::<f64>::identity(n, n) * n as f64;
        let rhs = DVector::<f64>::from_fn(n, |i, _| (i as f64).sin());
        let reference = a.clone().cholesky().unwrap().solve(&rhs);
        let x = super::spd_solve(a.clone(), &rhs).unwrap();
        assert!((&x - &reference).norm() <= 1e-10 * reference.norm(), "{}", (&x - &reference).norm());
        assert!((&a * &x - &rhs).norm() <= 1e-9 * rhs.norm());
        let mut indefinite = a;
        indefinite[(5, 5)] = -1e6;
        assert!(super::spd_solve(indefinite, &rhs).is_none());
        assert_eq!(super::spd_solve(DMatrix::zeros(0, 0), &DVector::zeros(0)).unwrap().len(), 0);
    }

    use super::*;
    #[test]
    fn parallel_schur_matches_serial_order_across_row_batches() {
        let dimension = 5 + 39 * 6;
        let blocks: Vec<_> = (0..70)
            .map(|point| {
                let mut cameras = vec![point % 40, (point + 1) % 40, (point + 7) % 40];
                cameras.sort();
                PointBlock {
                    inverse: Matrix3::identity() * (0.5 + point as f64 * 0.001),
                    gradient: Vector3::new(0.02, -0.03, 0.01),
                    cross: cameras
                        .into_iter()
                        .map(|camera| {
                            let (offset, n) = if camera == 0 {
                                (0, 5)
                            } else {
                                (5 + (camera - 1) * 6, 6)
                            };
                            (
                                offset,
                                CrossBlock::from_fn(n, |r, c| {
                                    ((point * 11 + camera * 7 + r * 3 + c) as f64).sin() * 0.01
                                }),
                            )
                        })
                        .collect(),
                }
            })
            .collect();
        let initial = DMatrix::identity(dimension, dimension);
        let initial_rhs = DVector::from_element(dimension, 0.01);
        let mut expected = initial.clone();
        let mut expected_rhs = initial_rhs.clone();
        for b in &blocks {
            eliminate(
                &mut expected,
                &mut expected_rhs,
                b.inverse,
                b.gradient,
                &b.cross,
            );
        }
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut actual = initial.clone();
            let mut right = initial_rhs.clone();
            pool.install(|| eliminate_parallel(&mut actual, &mut right, &blocks, &RowBlocks::of(&blocks, dimension)));
            // Only the lower triangle is eliminated, and only it is read by the solver.
            assert_eq!(actual.lower_triangle(), expected.lower_triangle());
            assert_eq!(right, expected_rhs);
            assert_eq!(spd_solve(actual, &right), spd_solve(expected.clone(), &expected_rhs));
        }
    }
}

/// Perspective-only refinement; ERP and Cube6 keep the original solver.
#[path = "pinhole_ba.rs"]
pub mod pinhole;
