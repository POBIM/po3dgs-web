// SPDX-License-Identifier: Apache-2.0
//! The whole session on a synthetic phone capture: arrays in, COLMAP binaries out.
use nalgebra::{UnitQuaternion, Vector3};
use pomap_core::{ImageInput, Options, Session, colmap::Lens, geometry::Pose, scene::Sensor};
use std::{cell::RefCell, rc::Rc, sync::RwLock};

/// A stop request reaches every session of the process, so the test that stops one runs alone.
static STOPPING: RwLock<()> = RwLock::new(());

const CAMERAS: usize = 12;
const POINTS: usize = 360;
const FOCAL: f64 = 900.;
const K: f64 = -0.03;

/// A room seen by a portrait camera that walks sideways and turns a little.
struct Capture {
    poses: Vec<Pose>,
    /// Per photo: the pixel of every visible point, and which point it is.
    views: Vec<Vec<(usize, [f64; 2])>>,
}

fn sensor() -> Sensor {
    Sensor {
        id: 1,
        model: "SIMPLE_RADIAL".into(),
        width: 1080,
        height: 1920,
        params: vec![FOCAL, 540., 960., K],
        body_from_sensor_qwxyz: [1., 0., 0., 0.],
        body_from_sensor_xyz: [0.; 3], known: None,
    }
}

/// Fixed pseudo-random stream in -1..1.
struct Noise(u64);
impl Noise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.
    }
}

fn capture() -> Capture {
    let mut noise = Noise(99);
    let points: Vec<Vector3<f64>> =
        (0..POINTS).map(|_| Vector3::new(3. * noise.next(), 2.5 * noise.next(), 5. + 1.8 * noise.next())).collect();
    let camera = sensor();
    let poses: Vec<Pose> = (0..CAMERAS)
        .map(|i| {
            let t = i as f64;
            let rotation = UnitQuaternion::from_euler_angles(0.01 * (t * 0.9).sin(), 0.025 * (t - 5.5), 0.01 * t.cos());
            let center = Vector3::new(0.28 * (t - 5.5), 0.08 * (t * 0.7).sin(), 0.1 * (t * 0.5).cos());
            Pose { rotation, translation: -(rotation * center) }
        })
        .collect();
    let views = poses
        .iter()
        .map(|pose| {
            let mut view = Vec::new();
            for (id, p) in points.iter().enumerate() {
                if let Ok([u, v]) = camera.project(pose.transform(*p)) {
                    let (u, v) = (u + 0.2 * noise.next(), v + 0.2 * noise.next());
                    if (0.0..1080.).contains(&u) && (0.0..1920.).contains(&v) {
                        view.push((id, [u, v]));
                    }
                }
            }
            view
        })
        .collect();
    Capture { poses, views }
}

/// A descriptor of its own for every point.
fn descriptor(point: usize) -> [f32; 128] {
    let mut noise = Noise(point as u64 * 7919 + 13);
    let d: [f32; 128] = std::array::from_fn(|_| noise.next() as f32);
    let norm = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    d.map(|v| v / norm)
}

fn add(session: &mut Session, index: usize, view: &[(usize, [f64; 2])], focal_px: Option<f64>) -> anyhow::Result<usize> {
    let keypoints: Vec<f32> = view.iter().flat_map(|(_, p)| p.map(|v| v as f32)).collect();
    let descriptors: Vec<f32> = view.iter().flat_map(|&(id, _)| descriptor(id)).collect();
    let rgb: Vec<u8> = view.iter().flat_map(|&(id, _)| [(id % 200) as u8 + 20, 90, 40]).collect();
    session.add_image(&ImageInput {
        name: &format!("frame_{index:04}.jpg"),
        width: 1080,
        height: 1920,
        focal_px,
        keypoints: &keypoints,
        scores: &vec![0.9; view.len()],
        descriptors: &descriptors,
        rgb: &rgb,
    })
}

/// Every point both photos see, as the matcher reports it.
fn matches(a: &[(usize, [f64; 2])], b: &[(usize, [f64; 2])]) -> (Vec<u32>, Vec<f32>) {
    let mut pairs = Vec::new();
    for (i, (id, _)) in a.iter().enumerate() {
        if let Some(j) = b.iter().position(|(other, _)| other == id) {
            pairs.extend([i as u32, j as u32]);
        }
    }
    let confidence = (0..pairs.len() / 2).map(|i| 0.5 + 0.4 * ((i % 7) as f32 / 7.)).collect();
    (pairs, confidence)
}

fn feed(session: &mut Session, c: &Capture, pairs: &[[usize; 2]]) -> usize {
    pairs
        .iter()
        .filter(|[a, b]| {
            let (m, s) = matches(&c.views[*a], &c.views[*b]);
            session.add_matches(*a, *b, &m, &s).unwrap() > 0
        })
        .count()
}

fn quiet(_: pomap_core::session::Progress) -> bool {
    true
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}
fn f64_at(bytes: &[u8], at: usize) -> f64 {
    f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

#[test]
fn a_capture_without_a_known_focal_length_is_reconstructed_and_exported() {
    let _shared = STOPPING.read().unwrap_or_else(|e| e.into_inner());
    let c = capture();
    let mut session = Session::new(Options::default()).unwrap();
    for (i, view) in c.views.iter().enumerate() {
        assert_eq!(add(&mut session, i, view, None).unwrap(), i);
    }
    let pairs = session.plan_pairs().unwrap();
    assert!((0..CAMERAS - 1).all(|i| pairs.contains(&[i, i + 1])), "neighbours are always matched");
    assert!(feed(&mut session, &c, &pairs) >= CAMERAS);

    let seen = Rc::new(RefCell::new(Vec::new()));
    let sink = seen.clone();
    session
        .reconstruct(move |p| {
            sink.borrow_mut().push(p);
            true
        })
        .unwrap();
    let seen = seen.borrow();
    assert!(seen.windows(2).all(|w| w[0].fraction <= w[1].fraction), "progress never goes back");
    assert!(seen.iter().all(|p| p.total == CAMERAS && (0.0..=1.).contains(&p.fraction)));
    assert!(seen.iter().any(|p| p.stage == "registering" && p.registered == CAMERAS && p.points > 100));

    let fine = session.plan_fine_pairs().unwrap();
    assert!(fine.iter().all(|p| !pairs.contains(p)), "pairs of the first pass are not asked for again");
    feed(&mut session, &c, &fine);
    session.refine(quiet).unwrap();

    let stats = session.stats().unwrap();
    assert_eq!((stats.registered_images, stats.total_images, stats.pass), (CAMERAS, CAMERAS, "fine"));
    assert!(stats.warnings.is_empty(), "{:?}", stats.warnings);
    assert!(stats.missing.is_empty() && stats.quality_passed);
    assert!(stats.num_points > POINTS * 8 / 10, "{}", stats.num_points);
    assert!(stats.mean_reproj_error_px < 0.3, "{}", stats.mean_reproj_error_px);
    // The assumed focal length was 1663 px.
    let [f, cx, cy, k] = stats.sensors[0].params[..] else { panic!("SIMPLE_RADIAL expected") };
    assert!((f - FOCAL).abs() < 0.01 * FOCAL && (k - K).abs() < 0.01, "f={f} k={k}");
    assert_eq!([cx, cy], [540., 960.]);

    // Camera positions agree with the capture up to scale, rotation and shift.
    let cameras = session.cameras(Lens::Original).unwrap();
    let pairwise = |p: &dyn Fn(usize) -> Vector3<f64>| -> Vec<f64> {
        (0..CAMERAS).flat_map(|i| (i + 1..CAMERAS).map(move |j| (i, j))).map(|(i, j)| (p(i) - p(j)).norm()).collect()
    };
    let truth = pairwise(&|i| c.poses[i].center());
    let found = pairwise(&|i| Vector3::from(cameras[i].center));
    let scale = truth.iter().sum::<f64>() / found.iter().sum::<f64>();
    let size = truth.iter().copied().fold(0., f64::max);
    for (t, f) in truth.iter().zip(&found) {
        assert!((t - f * scale).abs() < 0.01 * size, "{t} {}", f * scale);
    }

    // COLMAP files: counts, camera model and a point whose track leads back to itself.
    for (lens, model_id, params) in [(Lens::Original, 2, 4), (Lens::Undistorted, 0, 3)] {
        let b = session.export(lens).unwrap();
        assert_eq!(u64_at(&b.cameras, 0), 1);
        assert_eq!(i32::from_le_bytes(b.cameras[12..16].try_into().unwrap()), model_id);
        assert_eq!((u64_at(&b.cameras, 16), u64_at(&b.cameras, 24)), (1080, 1920));
        assert_eq!(b.cameras.len(), 32 + 8 * params);
        assert_eq!(f64_at(&b.cameras, 32), f);

        let mut observations = Vec::new();
        let mut at = 8;
        for image in 0..u64_at(&b.images, 0) as usize {
            assert_eq!(u32::from_le_bytes(b.images[at..at + 4].try_into().unwrap()), image as u32 + 1);
            assert_eq!(f64_at(&b.images, at + 4), cameras[image].qwxyz[0]);
            at += 4 + 7 * 8 + 4;
            let end = at + b.images[at..].iter().position(|&c| c == 0).unwrap();
            assert_eq!(std::str::from_utf8(&b.images[at..end]).unwrap(), cameras[image].name);
            let n = u64_at(&b.images, end + 1) as usize;
            at = end + 9;
            observations.push((0..n).map(|i| ([f64_at(&b.images, at + 24 * i), f64_at(&b.images, at + 24 * i + 8)], u64_at(&b.images, at + 24 * i + 16))).collect::<Vec<_>>());
            at += 24 * n;
        }
        assert_eq!(at, b.images.len());
        assert_eq!(observations.iter().map(Vec::len).sum::<usize>(), stats.observations);

        let camera = Sensor { params: stats.sensors[0].params.clone(), ..sensor() };
        let camera = if params == 3 { camera.without_distortion() } else { camera };
        assert_eq!(u64_at(&b.points3d, 0) as usize, stats.num_points);
        let mut at = 8;
        for _ in 0..stats.num_points {
            let id = u64_at(&b.points3d, at);
            let xyz = Vector3::new(f64_at(&b.points3d, at + 8), f64_at(&b.points3d, at + 16), f64_at(&b.points3d, at + 24));
            let error = f64_at(&b.points3d, at + 35);
            let n = u64_at(&b.points3d, at + 43) as usize;
            let mut sum = 0.;
            for i in 0..n {
                let image = i32::from_le_bytes(b.points3d[at + 51 + 8 * i..][..4].try_into().unwrap()) as usize - 1;
                let slot = u32::from_le_bytes(b.points3d[at + 55 + 8 * i..][..4].try_into().unwrap()) as usize;
                let (pixel, point) = observations[image][slot];
                assert_eq!(point, id);
                let q = cameras[image].qwxyz;
                let rotation = UnitQuaternion::new_normalize(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]));
                let [u, v] = camera.project(rotation * xyz + Vector3::from(cameras[image].txyz)).unwrap();
                sum += (u - pixel[0]).hypot(v - pixel[1]);
            }
            assert!((sum / n as f64 - error).abs() < 1e-6, "stored error {error}, computed {}", sum / n as f64);
            at += 51 + 8 * n;
        }
        assert_eq!(at, b.points3d.len());
    }
}

/// The mapper gets a third of the points and completion adds the others where they belong.
#[test]
fn completion_adds_the_points_the_mapper_was_not_given() {
    completed(false);
}

#[test]
fn near_matches_of_two_photos_add_points() {
    completed(true);
}

fn completed(near: bool) {
    let _shared = STOPPING.read().unwrap_or_else(|e| e.into_inner());
    let c = capture();
    let some = |view: &[(usize, [f64; 2])]| -> Vec<_> { view.iter().filter(|(id, _)| id % 3 == 0).copied().collect() };
    let sparse = Capture { poses: c.poses.clone(), views: c.views.iter().map(|v| some(v)).collect() };
    let mut session = Session::new(Options::default()).unwrap();
    for (i, view) in sparse.views.iter().enumerate() {
        add(&mut session, i, view, Some(950.)).unwrap();
        let keypoints: Vec<f32> = c.views[i].iter().flat_map(|(_, p)| p.map(|v| v as f32)).collect();
        session.add_dense_keypoints(i, &keypoints, &vec![100; c.views[i].len() * 3]).unwrap();
        assert!(session.add_dense_keypoints(i, &[1080., 5.], &[0; 3]).is_err(), "outside the photo");
    }
    let pairs = session.plan_pairs().unwrap();
    feed(&mut session, &sparse, &pairs);
    session.reconstruct(quiet).unwrap();
    let fine = session.plan_fine_pairs().unwrap();
    feed(&mut session, &sparse, &fine);
    session.refine(quiet).unwrap();
    let before = session.stats().unwrap();
    let cameras = session.export(Lens::Original).unwrap().cameras;

    let pairs = session.plan_completion().unwrap();
    assert!(pairs.len() >= CAMERAS - 1);
    let mut anchored = 0;
    for &[a, b] in &pairs {
        let (m, _) = matches(&c.views[a], &c.views[b]);
        // The geometry handed to the matcher fits the features that belong together.
        let (ra, rb, g) = (session.completion_rays(a).unwrap(), session.completion_rays(b).unwrap(), session.completion_geometry(a, b).unwrap());
        for pair in m.chunks(2) {
            let (x, y) = (&ra[4 * pair[0] as usize..][..3], &rb[4 * pair[1] as usize..][..3]);
            let line: Vec<f32> = (0..3).map(|r| (0..3).map(|k| g[4 * r + k] * x[k]).sum()).collect();
            let miss: f32 = (0..3).map(|k| line[k] * y[k]).sum();
            assert!(miss.abs() < 0.004, "{miss}");
        }
        // The anchors lie on the rays of the features they came from.
        let anchors = session.completion_anchors(a, b).unwrap();
        for anchor in anchors.chunks(4) {
            let on = |rays: &[f32], p: &[f32]| rays.chunks(4).any(|r| (r[0] / r[2] - p[0]).abs() + (r[1] / r[2] - p[1]).abs() < 1e-4);
            assert!(on(&ra, &anchor[..2]) && on(&rb, &anchor[2..]), "{anchor:?}");
        }
        anchored += usize::from(!anchors.is_empty());
        assert!((0.05..0.12).contains(&g[3]), "80 of 1920 pixels at this focal length, not {}", g[3]);
        // Near matches only of neighbours: two photos have to be enough for those.
        if near && b == a + 1 {
            session.add_completion_matches(a, b, &m, &vec![0.1; m.len() / 2], true).unwrap();
        }
        session.add_completion_matches(a, b, if near { &[] } else { &m }, &vec![0.1; if near { 0 } else { m.len() / 2 }], false).unwrap();
    }
    assert!(anchored > 0);
    let report = session.complete().unwrap();
    assert_eq!(report.near > 0, near);
    let after = session.stats().unwrap();
    assert_eq!(after.num_points, before.num_points + report.near + report.added);
    assert!(before.num_points <= POINTS / 3 && after.num_points > POINTS * 8 / 10, "{} -> {}", before.num_points, after.num_points);
    assert!(after.mean_reproj_error_px < 0.3, "{}", after.mean_reproj_error_px);
    assert_eq!(session.export(Lens::Original).unwrap().cameras, cameras, "cameras stay");
    session.export(Lens::Undistorted).unwrap();
}

/// Someone who watches sees the cameras grow into the result, which is the same bytes as alone.
#[test]
fn a_live_view_ends_with_the_result_and_changes_nothing() {
    let _shared = STOPPING.read().unwrap_or_else(|e| e.into_inner());
    let c = capture();
    let maps = Rc::new(RefCell::new(Vec::new()));
    let run = |watched: bool| {
        let mut session = Session::new(Options::default()).unwrap();
        if watched {
            let sink = maps.clone();
            session.on_map(move |map| sink.borrow_mut().push(map));
        }
        for (i, view) in c.views.iter().enumerate() {
            add(&mut session, i, view, None).unwrap();
            let keypoints: Vec<f32> = view.iter().flat_map(|(_, p)| p.map(|v| v as f32)).collect();
            session.add_dense_keypoints(i, &keypoints, &vec![100; view.len() * 3]).unwrap();
        }
        let look = |session: &Session, a: usize, b: usize, given: usize| {
            if !watched {
                return;
            }
            let counts = session.pair_counts(a, b).unwrap();
            assert_eq!(counts.matches, given);
            assert!(counts.inliers <= counts.matches && (!counts.valid || counts.inliers > 0), "{counts:?}");
            // Every pair of pixels shown is one point seen by both photos.
            let sample = session.pair_sample(a, b).unwrap();
            assert_eq!(sample.len(), 4 * counts.inliers.min(48));
            let seen = |image: usize, x: f32, y: f32| -> Option<usize> {
                let near = |p: &[f64; 2]| (p[0] - f64::from(x) * 1080.).hypot(p[1] - f64::from(y) * 1920.) < 0.01;
                c.views[image].iter().find(|(_, p)| near(p)).map(|(id, _)| *id)
            };
            for m in sample.chunks(4) {
                let point = seen(a, m[0], m[1]);
                assert!(point.is_some() && point == seen(b, m[2], m[3]), "{m:?}");
            }
        };
        let pairs = session.plan_pairs().unwrap();
        assert!(session.pair_counts(0, 1).is_err(), "no matches yet");
        for &[a, b] in &pairs {
            feed(&mut session, &c, &[[a, b]]);
            look(&session, a, b, matches(&c.views[a], &c.views[b]).1.len());
        }
        session.reconstruct(quiet).unwrap();
        for [a, b] in session.plan_fine_pairs().unwrap() {
            feed(&mut session, &c, &[[a, b]]);
            look(&session, a, b, matches(&c.views[a], &c.views[b]).1.len());
        }
        session.refine(quiet).unwrap();
        for [a, b] in session.plan_completion().unwrap() {
            let (m, _) = matches(&c.views[a], &c.views[b]);
            let n = m.len() / 2;
            // The near search finds the first half, the one along the line all but the first.
            session.add_completion_matches(a, b, &m[..n / 2 * 2], &vec![0.1; n / 2], true).unwrap();
            session.add_completion_matches(a, b, &m[2.min(m.len())..], &vec![0.1; n.saturating_sub(1)], false).unwrap();
            look(&session, a, b, n - usize::from(n == 1));
        }
        session.complete().unwrap();
        session
    };
    let alone = run(false).export(Lens::Original).unwrap();
    assert!(maps.borrow().is_empty());
    let session = run(true);
    let b = session.export(Lens::Original).unwrap();
    assert!((b.cameras, b.images, b.points3d) == (alone.cameras, alone.images, alone.points3d), "the same bytes");

    let maps = maps.borrow();
    assert!(maps.len() >= 4, "one when the cameras start to come and one after each of three steps, not {}", maps.len());
    assert!((2..CAMERAS).contains(&maps[0].photos.len()), "the first comes early: {:?}", maps[0].photos);
    for map in maps.iter() {
        let (cameras, points) = (map.photos.len(), map.points.len() / 3);
        assert_eq!((map.poses.len(), map.fov.len(), map.k.len(), map.colors.len()), (7 * cameras, 2 * cameras, cameras, 3 * points));
        assert!(points >= 30 && map.points.iter().chain(&map.poses).all(|v| v.is_finite()));
    }
    let last = maps.last().unwrap();
    assert_eq!(last.photos, (0..CAMERAS as u32).collect::<Vec<_>>());
    assert_eq!(last.points.len(), 3 * session.stats().unwrap().num_points);
    assert_eq!(last.up, session.stats().unwrap().orientation.unwrap().up);
    for (camera, pose) in session.cameras(Lens::Original).unwrap().iter().zip(last.poses.chunks(7)) {
        let [w, x, y, z] = camera.qwxyz;
        let expected = [camera.center[0], camera.center[1], camera.center[2], -x, -y, -z, w].map(|v| v as f32);
        assert_eq!(pose, expected, "camera to world is the inverse of COLMAP's rotation");
    }
}

#[test]
fn features_and_matches_may_come_in_any_order_and_bad_ones_are_dropped() {
    let _shared = STOPPING.read().unwrap_or_else(|e| e.into_inner());
    let c = capture();
    let run = |messy: bool| {
        let options = Options { max_features: POINTS + 1, ..Default::default() };
        let mut session = Session::new(options).unwrap();
        let mut views = c.views.clone();
        if messy {
            // One feature outside the photo in front of all others shifts every index by one.
            for (i, view) in views.iter_mut().enumerate() {
                view.insert(0, (POINTS + i, [1080., 5.]));
            }
        }
        for (i, view) in views.iter().enumerate() {
            add(&mut session, i, view, Some(950.)).unwrap();
        }
        for [a, b] in session.plan_pairs().unwrap() {
            let (mut m, mut s) = matches(&views[a], &views[b]);
            if messy {
                // Reverse the order and add a match below the score limit.
                m = m.chunks(2).rev().flatten().copied().collect();
                s.reverse();
                let free = (0..views[a].len() as u32).find(|i| !m.chunks(2).any(|p| p[0] == *i));
                let other = (0..views[b].len() as u32).find(|j| !m.chunks(2).any(|p| p[1] == *j));
                if let (Some(i), Some(j)) = (free, other) {
                    m.extend([i, j]);
                    s.push(0.1);
                }
            }
            session.add_matches(a, b, &m, &s).unwrap();
        }
        session.reconstruct(quiet).unwrap();
        let b = session.export(Lens::Original).unwrap();
        (b.cameras, b.images, b.points3d)
    };
    assert!(run(false) == run(true), "the same capture must give the same bytes");
}

#[test]
fn pairs_checked_by_other_threads_give_the_same_model() {
    let _shared = STOPPING.read().unwrap_or_else(|e| e.into_inner());
    let c = capture();
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let mut session = Session::new(Options::default()).unwrap();
            for (i, view) in c.views.iter().enumerate() {
                add(&mut session, i, view, Some(950.)).unwrap();
            }
            let queue = |session: &mut Session, pairs: Vec<[usize; 2]>| {
                let mut told = Vec::new();
                for &[a, b] in &pairs {
                    let (m, s) = matches(&c.views[a], &c.views[b]);
                    session.queue_matches(a, b, &m, &s).unwrap();
                    assert!(session.queue_matches(a, b, &m, &s).is_err(), "asked twice");
                    told.extend(session.verified(false).unwrap());
                }
                told.extend(session.verified(true).unwrap());
                assert!(told.iter().all(|&[a, b]| session.pair_counts(a, b).is_ok()));
                told.sort();
                assert_eq!(told, pairs, "every pair is told once");
            };
            let pairs = session.plan_pairs().unwrap();
            queue(&mut session, pairs);
            session.reconstruct(quiet).unwrap();
            let pairs = session.plan_fine_pairs().unwrap();
            queue(&mut session, pairs);
            session.refine(quiet).unwrap();
            let b = session.export(Lens::Original).unwrap();
            (b.cameras, b.images, b.points3d)
        })
    };
    assert!(run(1) == run(4), "the same capture must give the same bytes");
}

#[test]
fn a_failed_second_pass_leaves_the_first_result() {
    let _shared = STOPPING.read().unwrap_or_else(|e| e.into_inner());
    let c = capture();
    let mut session = Session::new(Options::default()).unwrap();
    for (i, view) in c.views.iter().enumerate() {
        // Two photos at the end see nothing the others see.
        let view = if i < CAMERAS - 2 { view.clone() } else { view.iter().map(|&(id, p)| (id + 1000 * i, p)).collect() };
        add(&mut session, i, &view, Some(FOCAL)).unwrap();
    }
    for [a, b] in session.plan_pairs().unwrap() {
        let (m, s) = if b < CAMERAS - 2 { matches(&c.views[a], &c.views[b]) } else { Default::default() };
        session.add_matches(a, b, &m, &s).unwrap();
    }
    session.reconstruct(quiet).unwrap();
    assert!(session.plan_fine_pairs().unwrap().is_empty());
    session.refine(quiet).unwrap();
    let stats = session.stats().unwrap();
    assert_eq!((stats.registered_images, stats.pass), (CAMERAS - 2, "coarse"));
    assert_eq!(stats.missing, ["frame_0010.jpg", "frame_0011.jpg"]);
    assert!(stats.warnings.iter().any(|w| w.contains("10 of 12")), "{:?}", stats.warnings);
    assert_eq!(session.cameras(Lens::Original).unwrap().len(), CAMERAS - 2);
}

#[test]
fn a_stop_request_ends_the_call_and_the_session_can_go_on() {
    let _alone = STOPPING.write().unwrap_or_else(|e| e.into_inner());
    let c = capture();
    let mut session = Session::new(Options::default()).unwrap();
    for (i, view) in c.views.iter().enumerate() {
        add(&mut session, i, view, None).unwrap();
    }
    let pairs = session.plan_pairs().unwrap();
    feed(&mut session, &c, &pairs);
    assert!(session.reconstruct(|p| p.stage != "registering").is_err());
    assert!(session.stats().is_err(), "a stopped pass leaves no model");
    // The long solve at the end reports its iterations and can be stopped between two of them.
    let calls = Rc::new(RefCell::new(Vec::new()));
    let sink = calls.clone();
    let stopped = session.reconstruct(move |p| {
        if p.stage == "adjusting" {
            sink.borrow_mut().push(p.fraction);
        }
        sink.borrow().iter().filter(|f| **f > 0.8).count() < 2
    });
    assert!(stopped.is_err());
    let calls = calls.borrow();
    assert!(calls.windows(2).all(|w| w[0] <= w[1]) && *calls.last().unwrap() < 1., "{calls:?}");
    session.reconstruct(quiet).unwrap();
    assert_eq!(session.stats().unwrap().registered_images, CAMERAS);
}

#[test]
fn wrong_input_is_named_instead_of_reconstructed() {
    let _shared = STOPPING.read().unwrap_or_else(|e| e.into_inner());
    let c = capture();
    let error = |r: anyhow::Result<usize>| format!("{:#}", r.unwrap_err());
    let mut session = Session::new(Options::default()).unwrap();
    assert!(session.plan_pairs().is_err(), "no photos");
    let short = ImageInput {
        name: "a.jpg", width: 10, height: 10, focal_px: None, keypoints: &[1., 1.], scores: &[0.5], descriptors: &[0.; 64], rgb: &[0; 3],
    };
    assert!(error(session.add_image(&short)).contains("256 or 128 descriptor values"), "a 64-value descriptor is refused");
    for (name, descriptor) in [("loma.jpg", &[0.1; 256][..]), ("sift.jpg", &[0.1; 128][..])] {
        Session::new(Options::default()).unwrap().add_image(&ImageInput { name, descriptors: descriptor, ..short }).unwrap();
    }
    add(&mut session, 0, &c.views[0], None).unwrap();
    assert!(error(add(&mut session, 0, &c.views[0], None)).contains("duplicate"));
    add(&mut session, 1, &c.views[1], None).unwrap();
    add(&mut session, 2, &c.views[2], None).unwrap();
    assert!(session.add_matches(0, 1, &[], &[]).is_err(), "before planning");
    session.plan_pairs().unwrap();
    assert!(session.add_matches(1, 0, &[], &[]).is_err(), "not a planned pair");
    assert!(error(session.add_matches(0, 1, &[0, 0, 0, 1], &[0.9, 0.9])).contains("matched twice"));
    assert!(error(session.add_matches(0, 1, &[0, 0, 1, 0], &[0.9, 0.9])).contains("matched twice"));
    assert!(error(session.add_matches(0, 1, &[0, 99999], &[0.9])).contains("missing feature"));
    assert!(error(session.add_matches(0, 1, &[0, 0], &[7.])).contains("confidence"));
    assert_eq!(session.add_matches(0, 1, &[], &[]).unwrap(), 0);
    assert!(error(session.add_matches(0, 1, &[], &[])).contains("already"));
    assert!(session.reconstruct(quiet).is_err(), "nothing overlaps");
    assert!(Session::new(Options { neighbors: 0, ..Default::default() }).is_err());
    assert!(serde_json::from_str::<Options>(r#"{"neighbours":6}"#).is_err(), "unknown settings are refused");
    assert_eq!(serde_json::from_str::<Options>(r#"{"planner":"coverage"}"#).unwrap().max_features, 2048);
}
