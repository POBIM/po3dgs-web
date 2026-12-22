// SPDX-License-Identifier: Apache-2.0
//! Cholesky solve of the reduced camera system, the dense step of every bundle adjustment.
//!
//! The desktop calls LAPACK (Accelerate) or faer here. This blocked version needs neither, gives
//! the same bits natively and in a browser, and uses two-lane SIMD where the target has it. The
//! `accelerate` feature switches Apple builds back to LAPACK for runs that are compared with
//! desktop models.
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

/// Columns factorized at a time: a 48 x 1200 panel of f64 stays inside a 512 KiB cache.
const BLOCK: usize = 48;
/// Finished entries below which an update of [`BLOCK`] columns is not worth waking other threads.
const SHARED: usize = 1 << 14;
/// Rows that one of them copies at a time.
const ROWS: usize = 32;

/// Solves `a x = rhs` for a symmetric positive definite `a`, reading only its lower triangle.
/// `None` when `a` is not positive definite or the sizes do not fit.
pub fn spd_solve(a: DMatrix<f64>, rhs: &DVector<f64>) -> Option<DVector<f64>> {
    let n = a.nrows();
    if n != a.ncols() || n != rhs.len() {
        return None;
    }
    if n == 0 {
        return Some(DVector::zeros(0));
    }
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    {
        accelerate(a, rhs.clone())
    }
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    {
        portable(a, rhs.clone())
    }
}

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
fn accelerate(mut a: DMatrix<f64>, mut b: DVector<f64>) -> Option<DVector<f64>> {
    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn dpotrf_(uplo: *const u8, n: *const i32, a: *mut f64, lda: *const i32, info: *mut i32);
        fn dpotrs_(
            uplo: *const u8, n: *const i32, nrhs: *const i32, a: *const f64, lda: *const i32,
            b: *mut f64, ldb: *const i32, info: *mut i32,
        );
    }
    let (size, one, lower) = (i32::try_from(a.nrows()).ok()?, 1i32, b'L');
    let mut info = 0i32;
    // SAFETY: nalgebra storage is column-major with leading dimension n, as LAPACK expects, and
    // both buffers have the sizes passed here.
    unsafe { dpotrf_(&lower, &size, a.as_mut_ptr(), &size, &mut info) };
    if info != 0 {
        return None;
    }
    // SAFETY: as above; `a` now holds the factor.
    unsafe { dpotrs_(&lower, &size, &one, a.as_ptr(), &size, b.as_mut_ptr(), &size, &mut info) };
    (info == 0).then_some(b)
}

#[allow(dead_code)] // Only tests call it when `accelerate` replaces it.
fn portable(mut a: DMatrix<f64>, mut b: DVector<f64>) -> Option<DVector<f64>> {
    let n = a.nrows();
    factorize(a.as_mut_slice(), n)?;
    let (l, x) = (a.as_slice(), b.as_mut_slice());
    for j in 0..n {
        let column = &l[j * n..(j + 1) * n];
        x[j] /= column[j];
        let value = x[j];
        for (xi, lij) in x[j + 1..].iter_mut().zip(&column[j + 1..]) {
            *xi -= lij * value;
        }
    }
    for j in (0..n).rev() {
        let column = &l[j * n..(j + 1) * n];
        x[j] = (x[j] - dot(&column[j + 1..], &x[j + 1..])) / column[j];
    }
    b.iter().all(|v| v.is_finite()).then_some(b)
}

/// Left-looking blocked Cholesky of the lower triangle of a column-major `n` x `n` matrix.
fn factorize(a: &mut [f64], n: usize) -> Option<()> {
    // Rows `start..n` of the finished columns, stored row by row so the update reads memory in
    // order: entry (row, k) is at (row - start) * start + k.
    let mut rows = Vec::new();
    for start in (0..n).step_by(BLOCK) {
        let end = (start + BLOCK).min(n);
        if start > 0 {
            rows.clear();
            rows.resize((n - start) * start, 0.);
            let shared = rows.len() >= SHARED;
            let finished = &a[..start * n];
            let copy = |(chunk, rows): (usize, &mut [f64])| {
                let from = start + chunk * ROWS;
                for (k, column) in finished.chunks_exact(n).enumerate() {
                    for (row, value) in rows.chunks_exact_mut(start).zip(&column[from..]) {
                        row[k] = *value;
                    }
                }
            };
            if shared {
                rows.par_chunks_mut(ROWS * start).enumerate().for_each(copy);
            } else {
                rows.chunks_mut(ROWS * start).enumerate().for_each(copy);
            }
            let rows = &rows[..];
            // Each column by itself, so the bits do not depend on who computes it.
            let update = |(at, column): (usize, &mut [f64])| {
                let right = &rows[at * start..(at + 1) * start];
                let left = rows[at * start..].chunks_exact(4 * start);
                let tail = left.remainder();
                let mut target = column[start + at..].chunks_exact_mut(4);
                for (block, t) in left.zip(&mut target) {
                    let d = dot4(block, right);
                    for lane in 0..4 {
                        t[lane] -= d[lane];
                    }
                }
                for (row, t) in tail.chunks_exact(start).zip(target.into_remainder()) {
                    *t -= dot(row, right);
                }
            };
            let block = &mut a[start * n..end * n];
            if shared {
                block.par_chunks_exact_mut(n).enumerate().for_each(update);
            } else {
                block.chunks_exact_mut(n).enumerate().for_each(update);
            }
        }
        for j in start..end {
            let (done, rest) = a.split_at_mut(j * n);
            let column = &mut rest[..n];
            for k in start..j {
                let source = &done[k * n..(k + 1) * n];
                let factor = source[j];
                for (c, s) in column[j..].iter_mut().zip(&source[j..]) {
                    *c -= factor * s;
                }
            }
            let pivot = column[j];
            if !(pivot > 0. && pivot.is_finite()) {
                return None;
            }
            let pivot = pivot.sqrt();
            column[j] = pivot;
            for c in &mut column[j + 1..] {
                *c /= pivot;
            }
        }
    }
    Some(())
}

/// Products of four consecutive rows (`rows` holds them back to back) with `right`.
fn dot4(rows: &[f64], right: &[f64]) -> [f64; 4] {
    let n = right.len();
    let (r0, rest) = rows.split_at(n);
    let (r1, rest) = rest.split_at(n);
    let (r2, r3) = rest.split_at(n);
    let r3 = &r3[..n];
    let mut sums = [[0f64; 2]; 4];
    let pairs = n / 2;
    for k in 0..pairs {
        let (i, j) = (2 * k, 2 * k + 1);
        let (x, y) = (right[i], right[j]);
        sums[0][0] += r0[i] * x;
        sums[0][1] += r0[j] * y;
        sums[1][0] += r1[i] * x;
        sums[1][1] += r1[j] * y;
        sums[2][0] += r2[i] * x;
        sums[2][1] += r2[j] * y;
        sums[3][0] += r3[i] * x;
        sums[3][1] += r3[j] * y;
    }
    let mut out = sums.map(|s| s[0] + s[1]);
    if n % 2 == 1 {
        for (o, r) in out.iter_mut().zip([r0, r1, r2, r3]) {
            *o += r[n - 1] * right[n - 1];
        }
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (ca, cb) = (a.chunks_exact(2), b.chunks_exact(2));
    let tail: f64 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    let mut sums = [0f64; 2];
    for (x, y) in ca.zip(cb) {
        sums[0] += x[0] * y[0];
        sums[1] += x[1] * y[1];
    }
    sums[0] + sums[1] + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    /// B B' + n I with a fixed pseudo-random B.
    fn system(n: usize) -> (DMatrix<f64>, DVector<f64>) {
        let mut state = 7u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let b = DMatrix::from_fn(n, n, |_, _| next());
        let rhs = DVector::from_fn(n, |_, _| next());
        (&b * b.transpose() + DMatrix::identity(n, n) * 0.5, rhs)
    }

    #[test]
    fn solves_every_block_boundary() {
        for n in [1, 2, 3, 5, 47, 48, 49, 50, 51, 95, 96, 97, 150, 211] {
            let (a, rhs) = system(n);
            let x = portable(a.clone(), rhs.clone()).unwrap();
            let residual = (&a * &x - &rhs).norm() / rhs.norm();
            assert!(residual < 1e-10, "n={n} residual={residual}");
            let reference = a.cholesky().unwrap().solve(&rhs);
            assert!((x - &reference).norm() < 1e-10 * reference.norm(), "n={n}");
        }
    }

    #[test]
    fn reads_only_the_lower_triangle() {
        let (a, rhs) = system(70);
        let mut broken = a.clone();
        for j in 0..70 {
            for i in 0..j {
                broken[(i, j)] = f64::NAN;
            }
        }
        assert_eq!(portable(a, rhs.clone()), portable(broken, rhs));
    }

    #[test]
    fn rejects_indefinite_nonfinite_and_mismatched_systems() {
        let (mut a, rhs) = system(60);
        a[(55, 55)] = -1.;
        assert!(spd_solve(a.clone(), &rhs).is_none());
        a[(55, 55)] = f64::NAN;
        assert!(spd_solve(a, &rhs).is_none());
        assert!(spd_solve(DMatrix::identity(3, 3), &DVector::zeros(2)).is_none());
        assert_eq!(spd_solve(DMatrix::zeros(0, 0), &DVector::zeros(0)).unwrap().len(), 0);
    }
}
