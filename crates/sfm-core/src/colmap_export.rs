// SPDX-License-Identifier: MIT
//! Serialize reconstructed SfM cameras and sparse 3D points into standard COLMAP binary format
//! (`cameras.bin`, `images.bin`, `points3D.bin`) directly in memory.

use crate::ba::TrackPoint;
use crate::geometry::{Intrinsics, Pose};

#[derive(Debug, Clone)]
pub struct ColmapBinaryBundle {
    pub cameras_bin: Vec<u8>,
    pub images_bin: Vec<u8>,
    pub points3d_bin: Vec<u8>,
}

pub struct RegisteredCameraRecord {
    pub view_id: usize,
    pub name: String,
    pub pose: Pose,
    pub intrinsics: Intrinsics,
}

pub fn export_colmap_binary(
    cameras: &[RegisteredCameraRecord],
    points: &[TrackPoint],
) -> ColmapBinaryBundle {
    // 1. cameras.bin (PINHOLE model_id = 1, one camera per view so mixed sizes/orientations work)
    let mut cameras_bin = Vec::with_capacity(8 + cameras.len() * 56);
    cameras_bin.extend_from_slice(&(cameras.len() as u64).to_le_bytes());
    for (idx, cam) in cameras.iter().enumerate() {
        let cam_id = (idx + 1) as i32;
        cameras_bin.extend_from_slice(&cam_id.to_le_bytes());
        cameras_bin.extend_from_slice(&1i32.to_le_bytes()); // PINHOLE
        cameras_bin.extend_from_slice(&(cam.intrinsics.width as u64).to_le_bytes());
        cameras_bin.extend_from_slice(&(cam.intrinsics.height as u64).to_le_bytes());
        cameras_bin.extend_from_slice(&cam.intrinsics.fx.to_le_bytes());
        cameras_bin.extend_from_slice(&cam.intrinsics.fy.to_le_bytes());
        cameras_bin.extend_from_slice(&cam.intrinsics.cx.to_le_bytes());
        cameras_bin.extend_from_slice(&cam.intrinsics.cy.to_le_bytes());
    }

    // 2. images.bin
    let mut images_bin = Vec::with_capacity(8 + cameras.len() * 128);
    images_bin.extend_from_slice(&(cameras.len() as u64).to_le_bytes());
    for (idx, cam) in cameras.iter().enumerate() {
        let img_id = (idx + 1) as i32;
        let q = cam.pose.rotation.into_inner();
        let t = cam.pose.translation;
        images_bin.extend_from_slice(&img_id.to_le_bytes());
        images_bin.extend_from_slice(&q.w.to_le_bytes());
        images_bin.extend_from_slice(&q.i.to_le_bytes());
        images_bin.extend_from_slice(&q.j.to_le_bytes());
        images_bin.extend_from_slice(&q.k.to_le_bytes());
        images_bin.extend_from_slice(&t.x.to_le_bytes());
        images_bin.extend_from_slice(&t.y.to_le_bytes());
        images_bin.extend_from_slice(&t.z.to_le_bytes());
        images_bin.extend_from_slice(&img_id.to_le_bytes()); // camera_id == img_id
        images_bin.extend_from_slice(cam.name.as_bytes());
        images_bin.push(0u8);
        images_bin.extend_from_slice(&0u64.to_le_bytes()); // 0 2D points needed for 3DGS
    }

    // 3. points3D.bin
    let mut points3d_bin = Vec::with_capacity(8 + points.len() * 51);
    points3d_bin.extend_from_slice(&(points.len() as u64).to_le_bytes());
    for (idx, pt) in points.iter().enumerate() {
        let pid = (idx + 1) as u64;
        points3d_bin.extend_from_slice(&pid.to_le_bytes());
        points3d_bin.extend_from_slice(&pt.xyz.x.to_le_bytes());
        points3d_bin.extend_from_slice(&pt.xyz.y.to_le_bytes());
        points3d_bin.extend_from_slice(&pt.xyz.z.to_le_bytes());
        points3d_bin.extend_from_slice(&pt.rgb);
        points3d_bin.extend_from_slice(&1.0f64.to_le_bytes()); // error
        points3d_bin.extend_from_slice(&0u64.to_le_bytes()); // track len
    }

    ColmapBinaryBundle {
        cameras_bin,
        images_bin,
        points3d_bin,
    }
}
