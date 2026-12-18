//! End-to-end test of the FULL Photo-to-3DGS pipeline:
//! Raw encoded PNG photos (ZERO known camera poses) ->
//!   `sfm_core::reconstruct_from_images` (SIFT-128 + 5-point RANSAC + P3P + Schur BA) ->
//!   COLMAP binary bundle ->
//!   `splat_core::parse_colmap_memory` ->
//!   `splat_core::WebTrainerCore` (GPU 3DGS training steps + preview + `.ply` export).

#[cfg(not(target_family = "wasm"))]
#[test]
fn full_pipeline_raw_photos_to_sfm_to_3dgs_training() {
    use glam::{Mat3, Quat, Vec3};
    use image::{ImageFormat, Rgb, RgbImage};
    use sfm_core::{RawImageInput, SfmConfig, reconstruct_from_images};
    use splat_core::dataset::{ColmapBytes, parse_colmap_memory};
    use splat_core::{TrainConfig, WebTrainerCore};
    use std::collections::HashMap;
    use std::io::Cursor;

    // 1. Ray-cast a richly textured 3D scene (colored textured box + backdrop wall + floor)
    //    from 8 orbiting viewpoints and encode each view to raw PNG bytes.
    let w = 320u32;
    let h = 240u32;
    let fx = 320.0f32 * 1.15;
    let fy = fx;
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;

    // Deterministic high-frequency multi-scale texture (checkerboard + spots + stripes)
    // so SIFT detects plenty of distinct, repeatable keypoints across viewpoints.
    let surface_color = |u: f32, v: f32, face_id: u32| -> [u8; 3] {
        let g1 = ((u * 7.0).sin() * (v * 7.0).cos()) * 0.5 + 0.5;
        let g2 = ((u * 19.0 + v * 11.0).sin() * (u * 13.0 - v * 23.0).cos()) * 0.5 + 0.5;
        let cell_x = (u * 6.0).floor() as i32;
        let cell_y = (v * 6.0).floor() as i32;
        let hash = ((cell_x.wrapping_mul(73856093) ^ cell_y.wrapping_mul(19349663) ^ (face_id as i32).wrapping_mul(83492791)) & 255) as f32 / 255.0;
        let spot = {
            let fx = (u * 6.0).fract() - 0.5;
            let fy = (v * 6.0).fract() - 0.5;
            if fx * fx + fy * fy < 0.08 { 0.85 } else { 0.15 }
        };
        let (br, bg, bb) = match face_id {
            0 => (0.85, 0.35, 0.25),
            1 => (0.25, 0.78, 0.45),
            2 => (0.28, 0.48, 0.90),
            3 => (0.88, 0.75, 0.22),
            4 => (0.75, 0.32, 0.82),
            _ => (0.62, 0.66, 0.70),
        };
        let m = (0.35 * g1 + 0.30 * g2 + 0.20 * hash + 0.15 * spot).clamp(0.05, 1.0);
        let r = ((br * 0.45 + m * 0.55) * 255.0).clamp(0.0, 255.0) as u8;
        let g = ((bg * 0.45 + (1.0 - 0.5 * m + 0.5 * hash) * 0.55) * 255.0).clamp(0.0, 255.0) as u8;
        let b = ((bb * 0.45 + (0.5 * g2 + 0.5 * spot) * 0.55) * 255.0).clamp(0.0, 255.0) as u8;
        [r, g, b]
    };

    let intersect_box = |ro: Vec3, rd: Vec3, bmin: Vec3, bmax: Vec3| -> Option<(f32, u32, f32, f32)> {
        let mut tmin = -1e9f32;
        let mut tmax = 1e9f32;
        let mut hit_face = 0u32;
        for axis in 0..3 {
            let inv = 1.0 / rd[axis];
            let mut t0 = (bmin[axis] - ro[axis]) * inv;
            let mut t1 = (bmax[axis] - ro[axis]) * inv;
            let mut face = (axis as u32) * 2;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
                face += 1;
            }
            if t0 > tmin {
                tmin = t0;
                hit_face = face;
            }
            tmax = tmax.min(t1);
            if tmax < tmin {
                return None;
            }
        }
        if tmin <= 0.05 {
            return None;
        }
        let p = ro + rd * tmin;
        let (u, v) = match hit_face / 2 {
            0 => (p.y, p.z),
            1 => (p.x, p.z),
            _ => (p.x, p.y),
        };
        Some((tmin, hit_face, u, v))
    };

    let n_views = 8usize;
    let mut raw_inputs = Vec::with_capacity(n_views);
    let mut image_map: HashMap<String, Vec<u8>> = HashMap::new();

    for vi in 0..n_views {
        // Arc around the front of the textured 3D blocks with good baseline & overlap.
        let yaw = -0.60 + (vi as f32 / (n_views - 1) as f32) * 1.20;
        let pitch = -0.18 + 0.12 * ((vi as f32) * 0.9).sin();
        let radius = 3.2f32;
        let pos = Vec3::new(
            radius * pitch.cos() * yaw.sin(),
            radius * pitch.sin(),
            radius * pitch.cos() * yaw.cos(),
        );
        let forward = (Vec3::ZERO - pos).normalize();
        let world_down = Vec3::new(0.0, -1.0, 0.0);
        let right = world_down.cross(forward).normalize();
        let down = forward.cross(right).normalize();
        let rot = Quat::from_mat3(&Mat3::from_cols(right, down, forward)).normalize();

        let mut img = RgbImage::new(w, h);
        for py in 0..h {
            for px in 0..w {
                let dir_cam = Vec3::new((px as f32 + 0.5 - cx) / fx, (py as f32 + 0.5 - cy) / fy, 1.0).normalize();
                let rd = (rot * dir_cam).normalize();

                let mut best_t = f32::INFINITY;
                let mut color = [18u8, 22u8, 32u8];

                // Foreground textured cube
                if let Some((t, face, u, v)) =
                    intersect_box(pos, rd, Vec3::new(-0.55, -0.55, -0.45), Vec3::new(0.55, 0.55, 0.45))
                    && t < best_t
                {
                    best_t = t;
                    color = surface_color(u + 1.0, v + 1.0, face);
                }
                // Secondary offset textured pillar
                if let Some((t, face, u, v)) =
                    intersect_box(pos, rd, Vec3::new(0.75, -0.65, -0.75), Vec3::new(1.25, 0.45, -0.15))
                    && t < best_t
                {
                    best_t = t;
                    color = surface_color(u + 3.0, v + 2.0, (face + 2) % 6);
                }
                // Textured backdrop wall at z = -1.4
                if rd.z < -1e-4 {
                    let t = (-1.4 - pos.z) / rd.z;
                    if t > 0.1 && t < best_t {
                        let p = pos + rd * t;
                        if p.x.abs() < 2.8 && p.y.abs() < 2.0 {
                            best_t = t;
                            color = surface_color(p.x * 0.7 + 4.0, p.y * 0.7 + 4.0, 5);
                        }
                    }
                }
                // Textured floor at y = -0.7
                if rd.y < -1e-4 {
                    let t = (-0.7 - pos.y) / rd.y;
                    if t > 0.1 && t < best_t {
                        let p = pos + rd * t;
                        if p.x.abs() < 2.8 && p.z.abs() < 2.8 {
                            color = surface_color(p.x * 0.8 + 2.0, p.z * 0.8 + 2.0, 3);
                        }
                    }
                }
                img.put_pixel(px, py, Rgb(color));
            }
        }

        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .expect("encode png");
        let name = format!("photo_{vi:02}.png");
        image_map.insert(name.clone(), png_bytes.clone());
        raw_inputs.push(RawImageInput {
            name,
            bytes: png_bytes,
            focal_px: None, // Unknown focal length — SfM estimates/uses prior automatically!
        });
    }

    // 2. Run pure-Rust SfM strictly from raw PNG bytes!
    let sfm_cfg = SfmConfig {
        max_image_dim: 320,
        max_features: 1200,
        ..Default::default()
    };
    let sfm = reconstruct_from_images(&raw_inputs, &sfm_cfg, |stage, p| {
        eprintln!("[SfM {:3.0}%] {stage}", p * 100.0);
    })
    .expect("SfM reconstruction from raw photos failed");

    eprintln!(
        "SfM finished: {}/{} cameras registered, {} 3D points, RMSE {:.3} px in {:.1} ms",
        sfm.stats.registered_images,
        sfm.stats.total_images,
        sfm.stats.num_points,
        sfm.stats.mean_reproj_error_px,
        sfm.stats.elapsed_ms,
    );
    assert!(
        sfm.stats.registered_images >= 6,
        "Expected at least 6/8 views registered, got {}",
        sfm.stats.registered_images
    );
    assert!(
        sfm.stats.num_points >= 40,
        "Expected >= 40 triangulated 3D points, got {}",
        sfm.stats.num_points
    );
    assert!(
        sfm.stats.mean_reproj_error_px < 3.0,
        "Reprojection error too high: {:.3} px",
        sfm.stats.mean_reproj_error_px
    );

    // 3. Hand reconstructed COLMAP binary bundle + raw PNG photos directly into GPU 3DGS trainer!
    let dataset = parse_colmap_memory(
        ColmapBytes {
            cameras: &sfm.colmap.cameras_bin,
            cameras_is_text: false,
            images: &sfm.colmap.images_bin,
            images_is_text: false,
            points3d: &sfm.colmap.points3d_bin,
            points3d_is_text: false,
            image_files: &image_map,
            max_dim: 160,
        },
        50_000,
    )
    .expect("parse_colmap_memory from SfM output failed");

    futures_lite::future::block_on(async {
        let ctx = splat_core::initialize().await.expect("GPU init");
        let train_cfg = TrainConfig {
            total_steps: 30,
            max_splats: 10_000,
            sh_degree: 1,
            refine_every: 100,
            ..Default::default()
        };
        let mut trainer =
            WebTrainerCore::from_dataset(ctx.device, dataset, train_cfg).expect("trainer init");

        let s1 = trainer.step().await.expect("step 1");
        let mut last = s1.clone();
        for _ in 0..14 {
            last = trainer.step().await.expect("train step");
        }
        eprintln!(
            "3DGS training from SfM output: step 1 loss={:.4} -> step {} loss={:.4} ({} splats)",
            s1.loss, last.step, last.loss, last.num_splats
        );
        assert!(last.loss.is_finite());

        let ply = trainer.export_ply().await.expect("export ply");
        assert!(ply.starts_with(b"ply\nformat binary_little_endian 1.0\n"));
        assert!(ply.len() > 1000);
    });
}
