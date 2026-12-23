// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/projection.rs and src/export.rs (f4d9086); see NOTICE.
//! The flat training views of a panorama: which cameras they have, and where the points of a model
//! that was made from whole panoramas lie in them. The pictures are made by the caller, see
//! packages/sdk/src/cameras/projector.ts.
use crate::{
    model::Model,
    scene::{Frame, RingLayout, Scene, Sensor, View, cube_layout, ring_face_count, ring_rotation},
};
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// How every panorama is cut into views.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Views {
    /// Height of a view in pixels.
    pub size: u32,
    /// Vertical field of view in degrees: 90, 100, 110 or 120.
    pub fov: f64,
    /// Views around the horizon: 4, 6, 8 or 10.
    pub horizontal: usize,
    /// `interior`, `exterior` or `triple-ring`.
    pub layout: String,
    /// Tilt of the rings in degrees; `interior` has none.
    pub pitch: f64,
    /// Width to height of the views around: `1:1`, `3:4` or `9:16`.
    pub aspect: String,
}

impl Views {
    fn ring(&self) -> Result<RingLayout> {
        Ok(match self.layout.as_str() {
            "interior" => RingLayout::Interior,
            "exterior" => RingLayout::Exterior,
            "triple-ring" => RingLayout::TripleRing,
            other => bail!("unsupported ring layout {other}"),
        })
    }

    pub fn sensors(&self) -> Result<Vec<Sensor>> {
        ensure!([90., 100., 110., 120.].contains(&self.fov), "unsupported view FOV");
        ring_sensors_aspect(self.size, self.fov, self.horizontal, self.ring()?, self.pitch, &self.aspect)
    }

    /// The panoramas of `scene` as rigs of views. A view is named as the desktop names its file:
    /// `body_000001_face_1.jpg` is the first view of the first panorama.
    pub fn scene(&self, scene: &Scene) -> Result<Scene> {
        ensure!(scene.kind == "equirectangular", "only panoramas are cut into views");
        let sensors = self.sensors()?;
        let frame = |f: &Frame| Frame {
            id: f.id,
            order: f.order,
            views: sensors
                .iter()
                .map(|s| View { sensor_id: s.id, name: format!("body_{:06}_face_{}.jpg", f.id, s.id), mask: None })
                .collect(),
        };
        let views = Scene {
            schema_version: 1,
            kind: "central_cube6".into(),
            image_root: ".".into(),
            mask_root: None,
            frames: scene.frames.iter().map(frame).collect(),
            ring_layout: Some(self.layout.clone()),
            ring_pitch_deg: (self.ring()? != RingLayout::Interior).then_some(self.pitch),
            sensors,
        };
        views.validate()?;
        Ok(views)
    }
}

/// Portrait sides use vertical FOV; square polar views use at least 110 degrees
/// to cover the curved boundary of the portrait ring, including at FOV90.
pub fn ring_sensors_aspect(
    size: u32,
    fov: f64,
    horizontal: usize,
    layout: RingLayout,
    ring_pitch_deg: f64,
    aspect: &str,
) -> Result<Vec<Sensor>> {
    let (num, den) = match aspect {
        "1:1" => (1, 1),
        "3:4" => (3, 4),
        "9:16" => (9, 16),
        _ => bail!("unsupported projection aspect"),
    };
    ensure!(matches!(horizontal, 4 | 6 | 8 | 10), "horizontal views must be 4, 6, 8 or 10");
    ensure!(aspect == "1:1" || horizontal >= 6, "portrait requires 6, 8 or 10 side views");
    ensure!(size % den == 0, "long edge must preserve the exact aspect ratio");
    ensure!(ring_pitch_deg.is_finite() && (0. ..=89.).contains(&ring_pitch_deg), "invalid ring pitch");
    ensure!(size > 0 && size <= 4096 && fov > 0. && fov < 170., "invalid view dimensions/FOV");
    let side_width = size / den * num;
    let horizontal_fov = 2. * ((num as f64 / den as f64) * (fov.to_radians() / 2.).tan()).atan();
    ensure!(
        horizontal_fov.to_degrees() + 1e-8 >= 360. / horizontal as f64,
        "side views leave horizontal gaps; increase FOV or side count"
    );
    let focal = size as f64 / (2. * (fov.to_radians() / 2.).tan());
    let polar_focal = size as f64 / (2. * (fov.max(110.).to_radians() / 2.).tan());
    Ok((0..ring_face_count(horizontal, layout))
        .map(|i| {
            let q = ring_rotation(i, horizontal, layout, ring_pitch_deg);
            let q = q.quaternion();
            // As the desktop has it: in a portrait triple ring only the first ring is portrait.
            let (width, focal) = if aspect == "1:1" || i < horizontal { (side_width, focal) } else { (size, polar_focal) };
            Sensor {
                id: i as u32 + 1,
                model: "PINHOLE".into(),
                width,
                height: size,
                params: vec![focal, focal, width as f64 / 2., size as f64 / 2.],
                body_from_sensor_qwxyz: [q.w, q.i, q.j, q.k],
                body_from_sensor_xyz: [0.; 3], known: None,
            }
        })
        .collect())
}

/// Every observation of a panorama in all the views that see it, in pixels of those views. `views`
/// is from [`Views::scene`]. A point that would lose observations is left out, except in an
/// exterior layout, which has no view of the sky.
pub fn view_observations(model: &Model, views: &Scene) -> Result<Model> {
    let incomplete_coverage = cube_layout(views)?.1 == RingLayout::Exterior;
    let mut points = Vec::with_capacity(model.points.len());
    for point in &model.points {
        let mut observations = Vec::new();
        for o in &point.observations {
            for s in &views.sensors {
                // Behind this view: another one sees it.
                let Ok([x, y]) = s.project(o.ray) else { continue };
                // At FOV90 a ray exactly on a seam has no overlapping view. Accept only roundoff at
                // the boundary, then store in [0,size).
                const EDGE_EPS: f64 = 1e-9;
                let (w, h) = (s.width as f64, s.height as f64);
                if x >= -EDGE_EPS && x <= w + EDGE_EPS && y >= -EDGE_EPS && y <= h + EDGE_EPS {
                    let mut seen = o.clone();
                    seen.sensor = s.id;
                    seen.pixel = [x.clamp(0., w.next_down()), y.clamp(0., h.next_down())];
                    observations.push(seen);
                }
            }
        }
        let complete = observations.len() >= point.observations.len();
        if !observations.is_empty() && (complete || incomplete_coverage) {
            let mut point = point.clone();
            point.observations = observations;
            points.push(point);
        }
    }
    if points.len() < model.points.len() && !incomplete_coverage {
        eprintln!(
            "{}",
            serde_json::json!({"stage": "cube_coverage_filter", "detail": {
                "dropped_points": model.points.len() - points.len(),
                "input_points": model.points.len(),
                "kept_points": points.len(),
                "policy": "drop_incomplete_track",
            }})
        );
    }
    Ok(Model { poses: model.poses.clone(), points, first: model.first, second: model.second })
}
