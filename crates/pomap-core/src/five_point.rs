// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/five_point.rs (f4d9086); see NOTICE.
//! Native calibrated five-point solver on unit bearings.
//! Polynomial constraints: det(E)=0 and 2 E E^T E-tr(E E^T)E=0.
//! Eliminate degree-three monomials and solve multiplication-by-z on the
//! ten-dimensional quotient basis. No external SfM code or process is used.
use nalgebra::{Matrix3, SMatrix, SVector, Vector3, linalg::Schur};
// Cubics, then [x²,xy,y²,xz,yz,z²,x,y,z,1].
const MON: [[u8; 3]; 20] = [
    [3, 0, 0],
    [2, 1, 0],
    [1, 2, 0],
    [0, 3, 0],
    [2, 0, 1],
    [1, 1, 1],
    [0, 2, 1],
    [1, 0, 2],
    [0, 1, 2],
    [0, 0, 3],
    [2, 0, 0],
    [1, 1, 0],
    [0, 2, 0],
    [1, 0, 1],
    [0, 1, 1],
    [0, 0, 2],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [0, 0, 0],
];
type Poly = SVector<f64, 20>;
fn mul(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::zeros();
    for i in 0..20 {
        if a[i] == 0. {
            continue;
        }
        for j in 0..20 {
            if b[j] == 0. {
                continue;
            }
            let m = [
                MON[i][0] + MON[j][0],
                MON[i][1] + MON[j][1],
                MON[i][2] + MON[j][2],
            ];
            if let Some(k) = MON.iter().position(|v| *v == m) {
                out[k] += a[i] * b[j];
            }
        }
    }
    out
}
/// Returns all numerically validated real roots in the affine nullspace chart.
/// Rank-deficient samples, failed elimination and non-convergent Schur are rejected.
pub fn solve(rays: &[(Vector3<f64>, Vector3<f64>)]) -> Vec<Matrix3<f64>> {
    if rays.len() != 5
        || rays.iter().any(|(a, b)| {
            !a.iter().chain(b.iter()).all(|v| v.is_finite())
                || (a.norm() - 1.).abs() > 1e-8
                || (b.norm() - 1.).abs() > 1e-8
        })
    {
        return vec![];
    }
    let mut q = SMatrix::<f64, 9, 9>::zeros();
    for (i, (a, b)) in rays.iter().enumerate() {
        for j in 0..3 {
            for k in 0..3 {
                q[(i, 3 * j + k)] = b[j] * a[k];
            }
        }
    }
    let svd = q.svd(false, true);
    if svd.singular_values[4] < 1e-9 * svd.singular_values[0] {
        return vec![];
    }
    let vt = svd.v_t.unwrap();
    let basis = SMatrix::<f64, 9, 4>::from_fn(|i, j| vt[(5 + j, i)]);
    let e: [[Poly; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut p = Poly::zeros();
            for k in 0..4 {
                p[16 + k] = basis[(i * 3 + j, k)];
            }
            p
        })
    });
    let eet: [[Poly; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| mul(&e[i][k], &e[j][k])).sum())
    });
    let trace = eet[0][0] + eet[1][1] + eet[2][2];
    let mut constraints = SMatrix::<f64, 10, 20>::zeros();
    for i in 0..3 {
        for j in 0..3 {
            let p = (0..3).map(|k| mul(&eet[i][k], &e[k][j]) * 2.).sum::<Poly>()
                - mul(&trace, &e[i][j]);
            constraints.row_mut(i * 3 + j).copy_from(&p.transpose());
        }
    }
    let det = mul(
        &e[0][0],
        &(mul(&e[1][1], &e[2][2]) - mul(&e[1][2], &e[2][1])),
    ) - mul(
        &e[0][1],
        &(mul(&e[1][0], &e[2][2]) - mul(&e[1][2], &e[2][0])),
    ) + mul(
        &e[0][2],
        &(mul(&e[1][0], &e[2][1]) - mul(&e[1][1], &e[2][0])),
    );
    constraints.row_mut(9).copy_from(&det.transpose());
    let left = constraints.fixed_columns::<10>(0).into_owned();
    let right = constraints.fixed_columns::<10>(10).into_owned();
    let Some(reduced) = left.full_piv_lu().solve(&right) else {
        return vec![];
    };
    if !reduced.iter().all(|v| v.is_finite())
        || (left * reduced - right).norm() > 1e-7 * (1. + right.norm())
    {
        return vec![];
    }
    let mut action = SMatrix::<f64, 10, 10>::zeros();
    for (i, row) in [4, 5, 6, 7, 8, 9].into_iter().enumerate() {
        action.row_mut(i).copy_from(&(-reduced.row(row)));
    }
    for (i, j) in [(6, 3), (7, 4), (8, 5), (9, 8)] {
        action[(i, j)] = 1.;
    }
    let Some(schur) = Schur::try_new(action, 1e-12, 1000) else {
        return vec![];
    };
    let mut result: Vec<Matrix3<f64>> = Vec::new();
    for root in schur.complex_eigenvalues().iter() {
        if root.im.abs() > 1e-8 * (1. + root.re.abs()) {
            continue;
        }
        let svd = (action - SMatrix::<f64, 10, 10>::identity() * root.re).svd(false, true);
        let vt = svd.v_t.unwrap();
        let v = vt.row(9);
        if v[9].abs() < 1e-10 {
            continue;
        }
        let coords = SVector::<f64, 4>::new(v[6] / v[9], v[7] / v[9], v[8] / v[9], 1.);
        let values = basis * coords;
        let mut matrix = Matrix3::from_fn(|i, j| values[i * 3 + j]);
        let norm = matrix.norm();
        if !norm.is_finite() || norm < 1e-12 {
            continue;
        }
        matrix /= norm;
        let gram = matrix * matrix.transpose();
        if matrix.determinant().abs() > 1e-6
            || (2. * gram * matrix - gram.trace() * matrix).norm() > 1e-6
            || rays.iter().any(|(a, b)| b.dot(&(matrix * a)).abs() > 1e-7)
        {
            continue;
        }
        if result
            .iter()
            .all(|e| (e - matrix).norm().min((e + matrix).norm()) > 1e-5)
        {
            result.push(matrix);
        }
    }
    result
}
