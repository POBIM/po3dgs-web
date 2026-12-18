//! Binary little-endian Gaussian Splatting `.ply` serializer (in-memory for WASM & native).

use crate::rendering::Splats;
use anyhow::{Result, ensure};
use std::io::Write;

pub async fn export_ply_bytes(s: Splats, step: u32, total: u32) -> Result<Vec<u8>> {
    let s = s.bake_min_scale();
    let n = s.num_splats() as usize;
    let coeffs = s.sh_coeffs.dims()[1];
    let degree = s.sh_degree();

    let transforms = s
        .transforms
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let sh = s
        .sh_coeffs
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let op = s
        .raw_opacities
        .val()
        .into_data_async()
        .await?
        .try_into_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;

    let bad_t = transforms.iter().filter(|x| !x.is_finite()).count();
    let bad_sh = sh.iter().filter(|x| !x.is_finite()).count();
    let bad_op = op.iter().filter(|x| !x.is_finite()).count();
    ensure!(
        bad_t == 0 && bad_sh == 0 && bad_op == 0,
        "Nonfinite PLY parameters (transforms={bad_t}, sh={bad_sh}, opacities={bad_op})"
    );

    let floats_per_vertex = 14 + coeffs * 3;
    let mut buf = Vec::with_capacity(1024 + n * floats_per_vertex * 4);
    write!(
        buf,
        "ply\nformat binary_little_endian 1.0\ncomment po3dgs-web SH{degree}; channel-major f_rest; wxyz rotations\ncomment iteration {step}\ncomment total_iterations {total}\nelement vertex {n}\n"
    )?;
    for name in ["x", "y", "z", "nx", "ny", "nz"] {
        writeln!(buf, "property float {name}")?;
    }
    for i in 0..3 {
        writeln!(buf, "property float f_dc_{i}")?;
    }
    for i in 0..(coeffs - 1) * 3 {
        writeln!(buf, "property float f_rest_{i}")?;
    }
    writeln!(buf, "property float opacity")?;
    for i in 0..3 {
        writeln!(buf, "property float scale_{i}")?;
    }
    for i in 0..4 {
        writeln!(buf, "property float rot_{i}")?;
    }
    writeln!(buf, "end_header")?;

    let mut row = Vec::with_capacity(floats_per_vertex);
    for i in 0..n {
        let t = &transforms[i * 10..i * 10 + 10];
        let h = &sh[i * coeffs * 3..(i + 1) * coeffs * 3];
        let raw_q = glam::Quat::from_xyzw(t[4], t[5], t[6], t[3]);
        let q = if raw_q.length_squared() > 1e-20 {
            raw_q.normalize()
        } else {
            glam::Quat::IDENTITY
        };
        row.clear();
        row.extend_from_slice(&t[..3]);
        row.extend([0.0f32; 3]);
        row.extend_from_slice(&h[..3]);
        for c in 0..3 {
            for k in 1..coeffs {
                row.push(h[k * 3 + c]);
            }
        }
        row.push(op[i]);
        row.extend_from_slice(&t[7..10]);
        row.extend([q.w, q.x, q.y, q.z]);
        for &x in &row {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    Ok(buf)
}
