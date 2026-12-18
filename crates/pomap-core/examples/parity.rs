// SPDX-License-Identifier: Apache-2.0
//! Runs a finished desktop job through [`Session`] and compares the results.
//!
//! ```text
//! cargo run --release -p pomap-core --example parity -- JOB_DIR [--exact] [--serial]
//!     [--coarse-only] [--record FILE] [--colmap DIR]
//! ```
//!
//! `JOB_DIR` holds `pomap-scene.json` and `pomap/`. The job's features and its matcher output go
//! into the session, so every difference comes from this crate. Reported: planned pairs, verified
//! pairs, cameras, points, reprojection error, focal length and camera positions after a
//! similarity alignment.
//!
//! `--exact` runs the ported modules on the job's own f64 pixels instead of the session's f32 ones.
//! `--serial` uses one thread, as the browser does. `--record` writes the session's input to FILE
//! for `crates/pomap-wasm/node/replay.mjs`. `--colmap` only compares the camera poses of a COLMAP
//! model (what `replay.mjs --out DIR` wrote) with the desktop's final model.
use anyhow::{Context, Result, ensure};
use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use pomap_core::{
    ImageInput, Options, Session, ba, coarse_to_fine,
    coarse_to_fine::Planner,
    colmap::{self, Lens},
    features::MapFeature,
    focal,
    geometry::{self, Pose},
    mapper,
    matching::Pair,
    model::Model,
    pair_graph,
    scene::Scene,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

struct Body {
    uv: Vec<[f64; 2]>,
    scores: Vec<f32>,
    rgb: Vec<u8>,
    descriptors: Vec<half::f16>,
}

/// `POMFEA02`: a 64-byte header, then 296 bytes a feature.
fn read_body(path: &Path) -> Result<Body> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    ensure!(&bytes[..8] == b"POMFEA02", "{}: unknown feature file", path.display());
    let mut body = Body { uv: vec![], scores: vec![], rgb: vec![], descriptors: vec![] };
    for r in bytes[64..].chunks_exact(296) {
        let f64_at = |i: usize| f64::from_le_bytes(r[i..i + 8].try_into().unwrap());
        body.uv.push([f64_at(8), f64_at(16)]);
        body.scores.push(f32::from_le_bytes(r[32..36].try_into()?));
        body.rgb.extend(&r[36..39]);
        body.descriptors.extend(r[40..].chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]])));
    }
    Ok(body)
}

fn json(path: &Path) -> Result<serde_json::Value> {
    serde_json::from_slice(&fs::read(path).with_context(|| path.display().to_string())?).with_context(|| path.display().to_string())
}

/// The pair as verified on the desktop and the matcher's confidences.
fn read_pair(dirs: &[PathBuf], a: u32, b: u32) -> Result<Option<(Pair, Vec<f32>)>> {
    for dir in dirs {
        let path = dir.join(format!("pair-{a}-{b}.json"));
        if path.exists() {
            let confidence = serde_json::from_slice(&fs::read(path.with_extension("confidence"))?)?;
            return Ok(Some((serde_json::from_slice(&fs::read(&path)?)?, confidence)));
        }
    }
    Ok(None)
}

fn plan(path: &Path) -> Result<Vec<[u32; 2]>> {
    Ok(serde_json::from_value(json(path)?["pairs"].clone())?)
}

/// A saved desktop model: poses, scene, and point count.
struct Reference {
    model: Model,
    scene: Scene,
}

fn newest(dir: &Path) -> Result<PathBuf> {
    let mut attempts: Vec<_> = fs::read_dir(dir)?.map(|e| e.map(|e| e.path())).collect::<std::io::Result<_>>()?;
    attempts.retain(|p| p.join("model/complete.json").exists());
    attempts.sort();
    attempts.pop().with_context(|| format!("no finished model in {}", dir.display()))
}

fn read_model(dir: &Path) -> Result<Reference> {
    let meta = json(&dir.join("model.json"))?;
    let poses: BTreeMap<u32, Pose> = serde_json::from_value(meta["poses"].clone())?;
    let scene: Scene = serde_json::from_value(meta["scene"].clone())?;
    let (points, tracks) = (fs::read(dir.join("points.bin"))?, fs::read(dir.join("tracks.bin"))?);
    let f64_at = |b: &[u8], i: usize| f64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let u64_at = |b: &[u8], i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let points = points[64..]
        .chunks_exact(64)
        .map(|p| {
            let (offset, count) = (u64_at(p, 48) as usize, u64_at(p, 56) as usize);
            pomap_core::model::Point {
                id: u64_at(p, 0),
                xyz: Vector3::new(f64_at(p, 8), f64_at(p, 16), f64_at(p, 24)),
                rgb: [p[32], p[33], p[34]],
                observations: tracks[64 + offset * 64..][..count * 64]
                    .chunks_exact(64)
                    .map(|t| pomap_core::model::Observation {
                        body: u32_at(t, 8),
                        sensor: u32_at(t, 12),
                        feature: u32_at(t, 16),
                        ray: Vector3::new(f64_at(t, 24), f64_at(t, 32), f64_at(t, 40)),
                        pixel: [f64_at(t, 48), f64_at(t, 56)],
                    })
                    .collect(),
            }
        })
        .collect();
    let id = |key: &str| -> Result<u32> { Ok(meta[key].as_u64().context("model gauge")? as u32) };
    Ok(Reference { model: Model { poses, points, first: id("first")?, second: id("second")? }, scene })
}

/// Camera distances after the best similarity, as median and maximum over the scene size (largest
/// distance of a reference camera from their mean, doubled), and the median and maximum angle.
fn align(ours: &Model, reference: &Model) -> Result<([f64; 2], [f64; 2])> {
    let common: Vec<u32> = ours.poses.keys().filter(|id| reference.poses.contains_key(id)).copied().collect();
    ensure!(common.len() >= 3, "fewer than three common cameras");
    let a: Vec<_> = common.iter().map(|id| ours.poses[id].center()).collect();
    let b: Vec<_> = common.iter().map(|id| reference.poses[id].center()).collect();
    let mean = |p: &[Vector3<f64>]| p.iter().sum::<Vector3<f64>>() / p.len() as f64;
    let (ma, mb) = (mean(&a), mean(&b));
    let covariance: Matrix3<f64> = a.iter().zip(&b).map(|(x, y)| (y - mb) * (x - ma).transpose()).sum();
    let svd = covariance.svd(true, true);
    let (u, vt) = (svd.u.context("svd")?, svd.v_t.context("svd")?);
    let mut d = Matrix3::identity();
    d[(2, 2)] = (u * vt).determinant().signum();
    let rotation = u * d * vt;
    let scale = (Matrix3::from_diagonal(&svd.singular_values) * d).trace() / a.iter().map(|x| (x - ma).norm_squared()).sum::<f64>();
    let size = 2. * b.iter().map(|y| (y - mb).norm()).fold(0., f64::max);
    let mut distance: Vec<f64> = a.iter().zip(&b).map(|(x, y)| (rotation * (x - ma) * scale + mb - y).norm() / size).collect();
    let q = UnitQuaternion::from_matrix(&rotation);
    let mut angle: Vec<f64> = common
        .iter()
        .map(|id| (ours.poses[id].rotation * q.inverse()).angle_to(&reference.poses[id].rotation).to_degrees())
        .collect();
    distance.sort_by(f64::total_cmp);
    angle.sort_by(f64::total_cmp);
    let summary = |v: &[f64]| [v[v.len() / 2], v[v.len() - 1]];
    Ok((summary(&distance), summary(&angle)))
}

fn compare(label: &str, model: &Model, scene: &Scene, reference: &Reference) -> Result<()> {
    let line = |name: &str, m: &Model, s: &Scene| -> Result<()> {
        let observations: usize = m.points.iter().map(|p| p.observations.len()).sum();
        let quality = ba::pinhole::quality_at(m, s, Some(1600));
        println!(
            "  {name:<8} cameras {:>3}  points {:>6}  observations {observations:>7}  mean {:.4} px  median {:.4} px  p95 {:.4} px  f {:.4}  k {:.6}",
            m.poses.len(), m.points.len(), colmap::mean_error_px(m, s)?,
            quality["median_px"].as_f64().unwrap_or(f64::NAN), quality["p95_px"].as_f64().unwrap_or(f64::NAN),
            s.sensors[0].params[0], s.sensors[0].params[3],
        );
        Ok(())
    };
    println!("{label}");
    line("ours", model, scene)?;
    line("desktop", &reference.model, &reference.scene)?;
    let ([median, max], [angle, max_angle]) = align(model, &reference.model)?;
    println!("  camera positions: median {median:.3e}, max {max:.3e} of the scene size; rotation median {angle:.2e}, max {max_angle:.2e} deg");
    let same = model.poses.iter().all(|(id, p)| reference.model.poses.get(id).is_some_and(|q| p.translation == q.translation && p.rotation == q.rotation));
    println!("  poses bit-identical: {same}");
    Ok(())
}

fn compare_plan(label: &str, ours: &BTreeSet<[u32; 2]>, desktop: &BTreeSet<[u32; 2]>) {
    println!(
        "{label}: ours {}, desktop {}, common {}, only ours {}, only desktop {}",
        ours.len(), desktop.len(), ours.intersection(desktop).count(),
        ours.difference(desktop).count(), desktop.difference(ours).count(),
    );
}

/// Pairs whose accept/reject decision or inlier set differs from the desktop's file.
fn compare_pairs<'a>(label: &str, ours: impl Iterator<Item = &'a Pair>, dirs: &[PathBuf]) -> Result<()> {
    let (mut pairs, mut label_differs, mut inliers_differ) = (0, 0, 0);
    let (mut valid, mut inliers, mut theirs) = (0, 0usize, 0usize);
    for p in ours {
        let Some((q, _)) = read_pair(dirs, p.a, p.b)? else { continue };
        pairs += 1;
        valid += usize::from(p.verification.label == "valid_translation");
        inliers += p.verification.inliers.len();
        theirs += q.verification.inliers.len();
        label_differs += usize::from(p.verification.label != q.verification.label);
        inliers_differ += usize::from(p.verification.inliers != q.verification.inliers);
    }
    println!("{label}: {pairs} pairs, {valid} valid; other decision {label_differs}, other inlier set {inliers_differ}; inliers ours {inliers}, desktop {theirs}");
    Ok(())
}

/// Layout, little endian: `POMREPL1`, photos u32, pairs u32; per photo name length u32, name, width
/// u32, height u32, features u32, keypoints f32 x 2n, scores f32 x n, descriptors f16 x 128n, rgb
/// u8 x 3n; per pair a u32, b u32, matches u32, indices u32 x 2m, confidence f32 x m.
fn record(path: &Path, scene: &Scene, bodies: &[Body], dirs: &[PathBuf], pairs: &BTreeSet<[u32; 2]>) -> Result<()> {
    let mut out = std::io::BufWriter::new(fs::File::create(path)?);
    let word = |out: &mut dyn Write, v: usize| out.write_all(&(v as u32).to_le_bytes());
    out.write_all(b"POMREPL1")?;
    word(&mut out, bodies.len())?;
    word(&mut out, pairs.len())?;
    for (frame, body) in scene.frames.iter().zip(bodies) {
        let (name, sensor) = (&frame.views[0].name, scene.sensor(frame.views[0].sensor_id)?);
        word(&mut out, name.len())?;
        out.write_all(name.as_bytes())?;
        for v in [sensor.width as usize, sensor.height as usize, body.scores.len()] {
            word(&mut out, v)?;
        }
        for v in body.uv.iter().flatten() {
            out.write_all(&(*v as f32).to_le_bytes())?;
        }
        for v in &body.scores {
            out.write_all(&v.to_le_bytes())?;
        }
        for v in &body.descriptors {
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(&body.rgb)?;
    }
    for &[a, b] in pairs {
        let (pair, confidence) = read_pair(dirs, a, b)?.context("recorded pair")?;
        for v in [a as usize - 1, b as usize - 1, confidence.len()] {
            word(&mut out, v)?;
        }
        for m in &pair.matches {
            word(&mut out, m.a)?;
            word(&mut out, m.b)?;
        }
        for c in confidence {
            out.write_all(&c.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

/// The desktop's own sequence on its own files, with f64 pixels.
fn exact(scene: &Scene, bodies: &[Body], job: &Path, coarse: &Reference, fine: &Reference, coarse_only: bool) -> Result<()> {
    let features: BTreeMap<u32, Vec<MapFeature>> = scene
        .frames
        .iter()
        .zip(bodies)
        .map(|(f, body)| {
            let of = |i: usize| MapFeature {
                u: body.uv[i][0],
                v: body.uv[i][1],
                sensor: f.views[0].sensor_id,
                id: i as u32,
                rgb: [body.rgb[3 * i], body.rgb[3 * i + 1], body.rgb[3 * i + 2]],
            };
            (f.id, (0..body.uv.len()).map(of).collect())
        })
        .collect();
    let coarse_dir = [job.join("pomap/coarse/matches")];
    let verify = |dirs: &[PathBuf], keys: &[[u32; 2]], poses: Option<&Model>| -> Result<Vec<Pair>> {
        keys.iter()
            .map(|&[a, b]| {
                let (mut pair, confidence) = read_pair(dirs, a, b)?.context("missing pair file")?;
                let rays = pair.matches.iter().map(|m| {
                    let (x, y) = (&features[&a][m.a], &features[&b][m.b]);
                    Ok((scene.sensor(x.sensor)?.bearing(x.u, x.v)?, scene.sensor(y.sensor)?.bearing(y.u, y.v)?))
                }).collect::<Result<Vec<_>>>()?;
                let prior = poses.and_then(|m| geometry::relative_pose(m.poses.get(&a)?, m.poses.get(&b)?));
                pair.verification = geometry::verify_guided(&rays, Some(&confidence), u64::from(a) << 32 | u64::from(b), prior.as_ref())?;
                Ok(pair)
            })
            .collect()
    };
    let coarse_pairs = verify(&coarse_dir, &plan(&coarse_dir[0].join("pair-plan.json"))?, None)?;
    compare_pairs("first pass, verification", coarse_pairs.iter(), &coarse_dir)?;

    let started = Instant::now();
    let mut calibrated = scene.clone();
    let mut pairs = coarse_pairs.clone();
    focal::initialize(&mut calibrated, &features, &mut pairs)?;
    pair_graph::filter(&mut pairs, None);
    let (model, _) = mapper::reconstruct_and_calibrate(&mut calibrated, &features, &pairs)?;
    println!("first pass mapped in {:.2} s", started.elapsed().as_secs_f64());
    compare("first pass", &model, &calibrated, coarse)?;
    if coarse_only {
        return Ok(());
    }

    let fine_plan = plan(&job.join("pomap/pair-plan.json"))?;
    let ours = coarse_to_fine::plan(scene, &model, &coarse_pairs, true, 15)?;
    compare_plan("second pass, planned pairs", &ours.pairs.iter().copied().collect(), &fine_plan.iter().copied().collect());
    let known: BTreeMap<_, _> = coarse_pairs.iter().map(|p| ([p.a, p.b], p)).collect();
    let fresh: Vec<_> = fine_plan.iter().filter(|k| !known.contains_key(*k)).copied().collect();
    let fine_dir = [job.join("pomap/matches")];
    let fresh = verify(&fine_dir, &fresh, Some(&model))?;
    compare_pairs("second pass, verification of new pairs", fresh.iter(), &fine_dir)?;
    let mut fine_pairs: BTreeMap<_, _> = fresh.into_iter().map(|p| ([p.a, p.b], p)).collect();
    fine_pairs.extend(fine_plan.iter().filter_map(|k| Some((*k, (*known.get(k)?).clone()))));
    let started = Instant::now();
    let (refined, camera, _) = coarse_to_fine::refine(
        scene, &calibrated, &features, fine_pairs.into_values().collect(), coarse_pairs, &model, Planner::Radius4, |_, _| Ok(()),
    )?;
    println!("second pass mapped in {:.2} s", started.elapsed().as_secs_f64());
    compare("second pass (the desktop model also has dense pairs)", &refined, &camera, fine)
}

fn session(scene: &Scene, bodies: &[Body], job: &Path, coarse: &Reference, fine: &Reference, coarse_only: bool, out: Option<&Path>) -> Result<()> {
    let dirs = [job.join("pomap/coarse/matches"), job.join("pomap/matches")];
    let mut session = Session::new(Options::default())?;
    for (frame, body) in scene.frames.iter().zip(bodies) {
        let sensor = scene.sensor(frame.views[0].sensor_id)?;
        let keypoints: Vec<f32> = body.uv.iter().flatten().map(|v| *v as f32).collect();
        let descriptors: Vec<f32> = body.descriptors.iter().map(|v| v.to_f32()).collect();
        session.add_image(&ImageInput {
            name: &frame.views[0].name,
            width: sensor.width,
            height: sensor.height,
            focal_px: None,
            keypoints: &keypoints,
            scores: &body.scores,
            descriptors: &descriptors,
            rgb: &body.rgb,
        })?;
    }
    let ids = |pairs: &[[usize; 2]]| -> BTreeSet<[u32; 2]> { pairs.iter().map(|&[a, b]| [a as u32 + 1, b as u32 + 1]).collect() };
    let feed = |session: &mut Session, pairs: &[[usize; 2]]| -> Result<BTreeSet<[u32; 2]>> {
        let mut fed = BTreeSet::new();
        for &[a, b] in pairs {
            let (a_id, b_id) = (a as u32 + 1, b as u32 + 1);
            // A pair only we planned has no matcher output; it counts as rejected.
            let Some((pair, confidence)) = read_pair(&dirs, a_id, b_id)? else { continue };
            let matches: Vec<u32> = pair.matches.iter().flat_map(|m| [m.a as u32, m.b as u32]).collect();
            session.add_matches(a, b, &matches, &confidence)?;
            fed.insert([a_id, b_id]);
        }
        Ok(fed)
    };
    let planned = session.plan_pairs()?;
    compare_plan("first pass, planned pairs", &ids(&planned), &plan(&dirs[0].join("pair-plan.json"))?.into_iter().collect());
    let mut recorded = feed(&mut session, &planned)?;
    compare_pairs("first pass, verification", session.pairs()[0].values(), &dirs[..1])?;
    session.reconstruct(|_| true)?;
    let (model, camera) = session.model()?;
    compare("first pass", model, camera, coarse)?;
    if !coarse_only {
        let missing = session.plan_fine_pairs()?;
        compare_plan("second pass, planned pairs", &ids(&session.fine_plan()), &plan(&job.join("pomap/pair-plan.json"))?.into_iter().collect());
        let fed = feed(&mut session, &missing)?;
        println!("second pass: {} pairs need the matcher, {} have desktop matches", missing.len(), fed.len());
        recorded.extend(fed);
        session.refine(|_| true)?;
        let (model, camera) = session.model()?;
        compare("second pass (the desktop model also has dense pairs)", model, camera, fine)?;
    }
    let stats = session.stats()?;
    println!("stages, ms: {}", serde_json::to_string(&stats.stages_ms)?);
    println!("pass {}, quality passed {}, warnings {:?}", stats.pass, stats.quality_passed, stats.warnings);
    let binaries = session.export(Lens::Original)?;
    println!("export: cameras {} B, images {} B, points3D {} B", binaries.cameras.len(), binaries.images.len(), binaries.points3d.len());
    if let Some(path) = out {
        record(path, scene, bodies, &dirs, &recorded)?;
        println!("recorded {} pairs to {}", recorded.len(), path.display());
    }
    Ok(())
}

/// Camera poses of a COLMAP `images.bin`, by the job's photo ids.
fn read_colmap_poses(path: &Path, scene: &Scene) -> Result<BTreeMap<u32, Pose>> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    let f64_at = |i: usize| f64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
    let u64_at = |i: usize| u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap()) as usize;
    let ids: BTreeMap<&str, u32> = scene.frames.iter().map(|f| (f.views[0].name.as_str(), f.id)).collect();
    let mut poses = BTreeMap::new();
    let mut at = 8;
    for _ in 0..u64_at(0) {
        // Image id, rotation and translation, camera id, name, features.
        let v: Vec<f64> = (0..7).map(|i| f64_at(at + 4 + 8 * i)).collect();
        at += 64;
        let end = at + bytes[at..].iter().position(|b| *b == 0).context("image name")?;
        let name = std::str::from_utf8(&bytes[at..end])?;
        let rotation = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(v[0], v[1], v[2], v[3]));
        poses.insert(*ids.get(name).with_context(|| format!("unknown photo {name}"))?, Pose { rotation, translation: Vector3::new(v[4], v[5], v[6]) });
        at = end + 9 + 24 * u64_at(end + 1);
    }
    ensure!(at == bytes.len(), "images.bin has {} bytes too many", bytes.len() - at);
    Ok(poses)
}

fn run(args: &[String]) -> Result<()> {
    let job = PathBuf::from(args.first().context("JOB_DIR is missing")?);
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(PathBuf::from);
    let out = value("--record");
    let scene: Scene = serde_json::from_slice(&fs::read(job.join("pomap-scene.json"))?)?;
    if let Some(dir) = value("--colmap") {
        let desktop = read_model(&newest(&job.join("pomap/maps"))?.join("model"))?.model;
        let poses = read_colmap_poses(&dir.join("images.bin"), &scene)?;
        let ours = Model { poses, points: vec![], first: desktop.first, second: desktop.second };
        let ([median, max], [angle, max_angle]) = align(&ours, &desktop)?;
        println!("{} cameras, desktop {}", ours.poses.len(), desktop.poses.len());
        println!("camera positions: median {median:.3e}, max {max:.3e} of the scene size; rotation median {angle:.2e}, max {max_angle:.2e} deg");
        return Ok(());
    }
    let bodies = scene
        .frames
        .iter()
        .map(|f| read_body(&job.join(format!("pomap/coarse/features/body-{}.bin", f.id))))
        .collect::<Result<Vec<_>>>()?;
    let coarse = read_model(&newest(&job.join("pomap/coarse/maps"))?.join("model"))?;
    let fine = read_model(&newest(&job.join("pomap/maps"))?.join("model"))?;
    if flag("--exact") {
        exact(&scene, &bodies, &job, &coarse, &fine, flag("--coarse-only"))
    } else {
        session(&scene, &bodies, &job, &coarse, &fine, flag("--coarse-only"), out.as_deref())
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--serial") {
        rayon::ThreadPoolBuilder::new().num_threads(1).use_current_thread().build_global()?;
    }
    run(&args)
}
