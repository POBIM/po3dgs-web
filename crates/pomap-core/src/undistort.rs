// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/undistort.rs and src/projection.rs (f4d9086); see NOTICE.
//! Resamples a SIMPLE_RADIAL photo to the ideal pinhole image the desktop trains on.
use crate::scene::Sensor;
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// `rgba` (row-major, 8 bits a channel) of `sensor`'s size without its radial distortion. The
/// camera of the result is [`Sensor::without_distortion`]. Pixels whose source lies outside the
/// photo, or next to a source pixel with alpha below 254, are transparent black.
pub fn rgba(sensor: &Sensor, rgba: &[u8]) -> Result<Vec<u8>> {
    sensor.validate()?;
    ensure!(sensor.model == "SIMPLE_RADIAL", "only SIMPLE_RADIAL photos are resampled");
    let (w, h) = (sensor.width as usize, sensor.height as usize);
    ensure!(rgba.len() == w * h * 4, "photo has {} bytes, {w} x {h} RGBA needs {}", rgba.len(), w * h * 4);
    let [f, cx, cy, k]: [f64; 4] = sensor.params[..].try_into()?;
    if k == 0. {
        return Ok(rgba.to_vec());
    }
    let mut out = vec![0u8; rgba.len()];
    out.par_chunks_exact_mut(w * 4).enumerate().for_each(|(row, line)| {
        for (column, pixel) in line.chunks_exact_mut(4).enumerate() {
            let nx = (column as f64 + 0.5 - cx) / f;
            let ny = (row as f64 + 0.5 - cy) / f;
            let r2 = nx * nx + ny * ny;
            let scale = 1. + k * r2;
            let u = f * scale * nx + cx;
            let v = f * scale * ny + cy;
            let inside = (0.5..=w as f64 - 0.5).contains(&u) && (0.5..=h as f64 - 0.5).contains(&v);
            if 1. + 3. * k * r2 > 0. && inside {
                sample(rgba, w, h, u - 0.5, v - 0.5, pixel);
            }
        }
    });
    Ok(out)
}

/// Bilinear sample at pixel-index coordinates (`x`, `y`), which lie inside the photo.
fn sample(rgba: &[u8], w: usize, h: usize, x: f64, y: f64, out: &mut [u8]) {
    let (ix, iy) = (x.floor(), y.floor());
    let (fx, fy) = (x - ix, y - iy);
    let mut color = [0f64; 3];
    let mut opaque = true;
    for dy in 0..2 {
        for dx in 0..2 {
            let px = (ix as usize + dx).min(w - 1);
            let py = (iy as usize + dy).min(h - 1);
            let weight = if dx == 0 { 1. - fx } else { fx } * if dy == 0 { 1. - fy } else { fy };
            let source = &rgba[(py * w + px) * 4..][..4];
            opaque &= weight <= 0. || source[3] >= 254;
            for (sum, &value) in color.iter_mut().zip(source) {
                *sum += weight * f64::from(value);
            }
        }
    }
    for (o, c) in out.iter_mut().zip(color) {
        *o = c.round().clamp(0., 255.) as u8;
    }
    out[3] = if opaque { 255 } else { 0 };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sensor(k: f64) -> Sensor {
        Sensor {
            id: 1,
            model: "SIMPLE_RADIAL".into(),
            width: 64,
            height: 48,
            params: vec![50., 32., 24., k],
            body_from_sensor_qwxyz: [1., 0., 0., 0.],
            body_from_sensor_xyz: [0.; 3], known: None,
        }
    }

    /// A horizontal and a vertical ramp, which bilinear sampling reproduces exactly.
    fn ramp() -> Vec<u8> {
        (0..48usize).flat_map(|y| (0..64usize).flat_map(move |x| [(3 * x) as u8, (4 * y) as u8, 7, 255])).collect()
    }

    #[test]
    fn an_output_pixel_shows_what_its_ray_hit_in_the_photo() {
        for k in [-0.15, 0.1] {
            let s = sensor(k);
            let out = rgba(&s, &ramp()).unwrap();
            let ideal = s.without_distortion();
            let mut seen = 0;
            for (x, y) in [(10usize, 12usize), (32, 24), (50, 30), (20, 40)] {
                let ray = ideal.bearing(x as f64 + 0.5, y as f64 + 0.5).unwrap();
                let [u, v] = s.project(ray).unwrap();
                let pixel = &out[(y * 64 + x) * 4..][..4];
                assert_eq!(pixel[3], 255);
                assert!((f64::from(pixel[0]) - 3. * (u - 0.5)).abs() <= 0.5 + 1e-9);
                assert!((f64::from(pixel[1]) - 4. * (v - 0.5)).abs() <= 0.5 + 1e-9);
                seen += 1;
            }
            assert_eq!(seen, 4);
        }
    }

    #[test]
    fn pixels_without_a_source_and_masked_sources_are_transparent() {
        // Pincushion: the corner of the ideal image lies outside the photo.
        let out = rgba(&sensor(0.1), &ramp()).unwrap();
        assert_eq!(out[..4], [0; 4]);
        let mut masked = ramp();
        masked[(24 * 64 + 32) * 4 + 3] = 0;
        let out = rgba(&sensor(0.1), &masked).unwrap();
        assert_eq!(out[(24 * 64 + 32) * 4 + 3], 0);
    }

    #[test]
    fn no_distortion_keeps_the_photo_and_wrong_input_is_rejected() {
        assert_eq!(rgba(&sensor(0.), &ramp()).unwrap(), ramp());
        assert!(rgba(&sensor(0.1), &ramp()[4..]).is_err());
        assert!(rgba(&sensor(0.1).without_distortion(), &ramp()).is_err());
    }
}
