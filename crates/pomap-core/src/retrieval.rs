// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/retrieval.rs (f4d9086); see NOTICE.
//! Coarse pair planner: centered residual VLAD-64 retrieval + top-512 descriptor MNN rerank.
//!
//! Replaces the HKM-512 TF-IDF shortlist (whose scores did not separate rejected from verified
//! pairs on 2K LoMa features) and gates long power-of-two temporal gaps by a cheap descriptor
//! check. Measured on four field captures (pinhole and dual fisheye): 19-61% fewer coarse
//! pairs with 65-98% of the tested ones verified, versus 35-89% before.
//!
//! Deterministic: k-means++ uses a fixed-seed generator and every reduction runs in a fixed
//! order, so a resumed match rebuilds exactly the recorded plan.
use crate::{features::Feature, scene::Scene};
use anyhow::{Result, ensure};
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

pub const VERSION: &str = "centered-vlad64-mnn512-v1";
const K: usize = 64;
const D: usize = crate::features::DESCRIPTOR;
const LLOYD_ITERATIONS: usize = 10;
/// Total k-means training descriptors (spread over the bodies, 16..128 each).
const TRAINING_TOTAL: usize = 40_000;
/// Strongest detector-ordered features per body used by the MNN check.
pub const MNN_FEATURES: usize = 512;
const MNN_RATIO: f32 = 0.88;
const MNN_MIN_COS: f32 = 0.68;
/// A pair is worth sending to LoMa when at least this many top-512 descriptors are mutual
/// nearest neighbours that pass the ratio and cosine tests.
pub const MNN_ACCEPT: usize = 4;
/// Temporal gaps always matched within a stream; longer power-of-two gaps (8..64) need MNN.
const ALWAYS_GAPS: [u32; 3] = [1, 2, 4];
/// Retrieval links kept per body even when no candidate reaches `MNN_ACCEPT`.
const FLOOR: usize = 2;
/// VLAD similarity below which a neighbour is not a candidate.
const MIN_SIMILARITY: f32 = 0.05;

fn unit(f: &Feature) -> Option<[f32; D]> {
    let mut d = f.descriptor_f32();
    let n = d.iter().map(|v| v * v).sum::<f32>().sqrt();
    (n.is_finite() && n > 1e-8).then(|| {
        for v in &mut d { *v /= n; }
        d
    })
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight independent lanes so the reduction vectorizes without fast-math.
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 { acc[l] += x[l] * y[l]; }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) { s += x * y; }
    s
}

fn nearest(d: &[f32; D], centers: &[[f32; D]]) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for (k, c) in centers.iter().enumerate() {
        let s = dot(d, c);
        if s > best.1 { best = (k, s); }
    }
    best.0
}

/// SplitMix64: a fixed, portable stream for k-means++ seeding.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
}

/// Spherical k-means (k-means++ seeding, cosine assignment, renormalized means).
fn train(samples: &[[f32; D]]) -> Vec<[f32; D]> {
    let mut rng = Rng(42);
    let mut centers = vec![samples[(rng.next() % samples.len() as u64) as usize]];
    let sq = |a: &[f32; D], b: &[f32; D]| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() as f64;
    let mut min_d2: Vec<f64> = samples.par_iter().map(|s| sq(s, &centers[0])).collect();
    while centers.len() < K.min(samples.len()) {
        let total: f64 = min_d2.iter().sum();
        if total <= 1e-12 { break; }
        let mut target = rng.uniform() * total;
        let mut pick = samples.len() - 1;
        for (i, &w) in min_d2.iter().enumerate() {
            if target < w { pick = i; break; }
            target -= w;
        }
        let c = samples[pick];
        centers.push(c);
        min_d2.par_iter_mut().zip(samples.par_iter()).for_each(|(m, s)| *m = m.min(sq(s, &c)));
    }
    let normalize = |c: &mut [f32; D]| {
        let n = c.iter().map(|v| v * v).sum::<f32>().sqrt();
        if n > 1e-8 { for v in c.iter_mut() { *v /= n; } }
    };
    centers.iter_mut().for_each(normalize);
    for _ in 0..LLOYD_ITERATIONS {
        let labels: Vec<usize> = samples.par_iter().map(|s| nearest(s, &centers)).collect();
        let mut sums = vec![[0f64; D]; centers.len()];
        let mut counts = vec![0usize; centers.len()];
        for (s, &k) in samples.iter().zip(&labels) {
            counts[k] += 1;
            for j in 0..D { sums[k][j] += s[j] as f64; }
        }
        for k in 0..centers.len() {
            if counts[k] > 0 {
                let mut c = [0f32; D];
                for j in 0..D { c[j] = (sums[k][j] / counts[k] as f64) as f32; }
                normalize(&mut c);
                centers[k] = c;
            }
        }
    }
    centers
}

/// Residual VLAD with signed square root, intra- and global L2 normalization.
fn vlad(descriptors: impl Iterator<Item = [f32; D]>, centers: &[[f32; D]]) -> Vec<f32> {
    let mut v = vec![0f32; K * D];
    for d in descriptors {
        let k = nearest(&d, centers);
        for j in 0..D { v[k * D + j] += d[j] - centers[k][j]; }
    }
    for block in v.chunks_exact_mut(D) {
        for x in block.iter_mut() { *x = x.signum() * x.abs().sqrt(); }
        let n = block.iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > 1e-8 { for x in block.iter_mut() { *x /= n; } } else { block.fill(0.); }
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 1e-8 { for x in &mut v { *x /= n; } }
    v
}

/// Mutual nearest neighbours between two unit-descriptor sets (ratio + cosine tests).
pub fn mnn(a: &[[f32; D]], b: &[[f32; D]]) -> usize {
    if a.len() < 4 || b.len() < 4 { return 0; }
    // Column i of `s` (contiguous) holds the similarities of a[i] to every b.
    let mb = DMatrix::<f32>::from_fn(b.len(), D, |j, k| b[j][k]);
    let ma = DMatrix::<f32>::from_fn(D, a.len(), |k, i| a[i][k]);
    let s = mb * ma;
    let mut col_best = vec![(usize::MAX, f32::NEG_INFINITY); b.len()];
    let mut row = Vec::with_capacity(a.len());
    for i in 0..a.len() {
        let (mut i1, mut s1, mut s2) = (0, f32::NEG_INFINITY, -2f32);
        for (j, &v) in s.column(i).iter().enumerate() {
            if v > s1 { s2 = s1; s1 = v; i1 = j; } else if v > s2 { s2 = v; }
            if v > col_best[j].1 { col_best[j] = (i, v); }
        }
        row.push((i1, s1, s2.max(-2.)));
    }
    row.iter().enumerate().filter(|&(i, &(i1, s1, s2))| {
        let d1 = (2. - 2. * s1).max(0.);
        let d2 = (2. - 2. * s2).max(1e-8);
        col_best[i1].0 == i && s1 >= MNN_MIN_COS && d1 < MNN_RATIO * MNN_RATIO * d2
    }).count()
}

fn key(a: u32, b: u32) -> [u32; 2] { [a.min(b), a.max(b)] }

/// Plans the coarse graph. `base` is the temporal superset (power-of-two gaps <= 64 within a
/// stream); gaps 1, 2, 4 are kept, longer ones only with `MNN_ACCEPT` mutual matches. Each body
/// then adds up to `neighbors` visually retrieved, time-diverse links that pass the MNN check.
pub fn plan(
    scene: &Scene,
    data: &BTreeMap<u32, Vec<Feature>>,
    base: &[[u32; 2]],
    neighbors: usize,
    window: usize,
    stop: impl Fn() -> Result<()> + Sync,
) -> Result<(Vec<[u32; 2]>, serde_json::Value)> {
    let start = web_time::Instant::now();
    ensure!((1..=32).contains(&neighbors), "VLAD retrieval needs 1..32 neighbours per body");
    let mut frames: Vec<_> = scene.frames.iter().collect();
    frames.sort_by_key(|f| f.order);
    let ids: Vec<u32> = frames.iter().map(|f| f.id).collect();
    ensure!(ids.iter().all(|id| data.contains_key(id)), "missing retrieval body");
    let index: BTreeMap<u32, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let orders: Vec<u32> = frames.iter().map(|f| f.order).collect();
    let streams: Vec<Option<u32>> = frames.iter().map(|f| f.views.first().map(|v| v.sensor_id)).collect();
    // Full unit descriptors are rebuilt per body when needed (f32 copies of every feature would
    // double the resident set on large scenes); only the strongest 512 per body stay resident.
    let units = |id: &u32| data[id].iter().filter_map(unit);
    let counts: Vec<usize> = ids.par_iter().map(|id| units(id).count()).collect();
    let m = ids.len();
    let top_owned: Vec<Vec<[f32; D]>> = ids.par_iter().map(|id| units(id).take(MNN_FEATURES).collect()).collect();
    let top: Vec<&[[f32; D]]> = top_owned.iter().map(Vec::as_slice).collect();
    stop()?;

    // 1. Long temporal gaps: one parallel MNN batch.
    let mut mnn_cache = BTreeMap::<[u32; 2], usize>::new();
    let mut pairs = BTreeSet::new();
    let mut gated = Vec::new();
    for &[a, b] in base {
        let (i, j) = (index[&a], index[&b]);
        if ALWAYS_GAPS.contains(&orders[i].abs_diff(orders[j])) { pairs.insert(key(a, b)); } else { gated.push((i, j)); }
    }
    let scores: Vec<usize> = gated.par_iter().map(|&(i, j)| mnn(top[i], top[j])).collect();
    let mut gated_kept = 0;
    for (&(i, j), &s) in gated.iter().zip(&scores) {
        mnn_cache.insert(key(ids[i], ids[j]), s);
        if s >= MNN_ACCEPT { pairs.insert(key(ids[i], ids[j])); gated_kept += 1; }
    }
    let temporal = pairs.len();
    stop()?;

    // 2. Centered VLAD-64 global descriptors.
    let per_body = (TRAINING_TOTAL / m.max(1)).clamp(16, 128);
    let samples: Vec<[f32; D]> = ids.par_iter().zip(&counts).flat_map_iter(|(id, &n)| {
        units(id).step_by((n / per_body).max(1)).take(per_body)
    }).collect();
    let (similar, words) = if samples.len() >= K {
        let centers = train(&samples);
        let mut v: Vec<Vec<f32>> = ids.par_iter().map(|id| vlad(units(id), &centers)).collect();
        // Subtract the scene mean so shared background (sky, road, grass) stops dominating.
        let mut mean = vec![0f64; K * D];
        for row in &v { for (s, x) in mean.iter_mut().zip(row) { *s += *x as f64; } }
        let mean: Vec<f32> = mean.iter().map(|s| (*s / m as f64) as f32).collect();
        v.par_iter_mut().for_each(|row| {
            for (x, c) in row.iter_mut().zip(&mean) { *x -= c; }
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            if n > 1e-8 { for x in row.iter_mut() { *x /= n; } }
        });
        stop()?;
        let shortlist = (10 * neighbors).max(60);
        // One m x m Gram product (BLAS-style GEMM) instead of m^2 scalar dot products.
        let vm = DMatrix::<f32>::from_fn(K * D, m, |r, c| v[c][r]);
        drop(v);
        let gram = vm.transpose() * &vm;
        drop(vm);
        let similar: Vec<Vec<(usize, f32)>> = (0..m).into_par_iter().map(|i| {
            let mut row: Vec<(usize, f32)> = gram.column(i).iter().enumerate().filter(|&(j, _)| j != i).map(|(j, &s)| (j, s)).collect();
            row.sort_by(|a, b| b.1.total_cmp(&a.1).then(ids[a.0].cmp(&ids[b.0])));
            row.truncate(shortlist);
            row
        }).collect();
        (similar, centers.len())
    } else {
        (vec![vec![]; m], 0)
    };
    stop()?;

    // 3. Per body: time-diverse VLAD candidates, MNN rerank, keep the best `neighbors`.
    let pool = 3 * neighbors;
    let mut retrieval = Vec::new();
    let (mut added, mut floor_added, mut tested) = (0usize, 0usize, 0usize);
    for i in 0..m {
        if i % 64 == 0 { stop()?; }
        let mut bins = BTreeSet::new();
        let mut candidates = Vec::new();
        for &(j, s) in &similar[i] {
            // Dissimilar views are not candidates, except to fill the safety floor of a body
            // that resembles nothing (its centered VLAD scores can all be near zero).
            if s < MIN_SIMILARITY && candidates.len() >= FLOOR { break; }
            let p = key(ids[i], ids[j]);
            if pairs.contains(&p) { continue; }
            if window > 0 && !bins.insert((streams[j], orders[j] as usize / window)) { continue; }
            candidates.push((j, p, s));
            if candidates.len() >= pool { break; }
        }
        let missing: Vec<_> = candidates.iter().filter(|c| !mnn_cache.contains_key(&c.1)).map(|c| (c.0, c.1)).collect();
        tested += missing.len();
        let fresh: Vec<_> = missing.par_iter().map(|&(j, p)| (p, mnn(top[i], top[j]))).collect();
        mnn_cache.extend(fresh);
        let mut scored: Vec<_> = candidates.iter().map(|&(j, p, s)| (mnn_cache[&p], j, p, s)).collect();
        // Most mutual matches first; VLAD similarity, then ID, break ties deterministically.
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(b.3.total_cmp(&a.3)).then(a.2.cmp(&b.2)));
        // Safety floor: a body whose candidates all miss `MNN_ACCEPT` (motion blur, low
        // texture) still keeps its best `FLOOR` so it cannot drop out of the graph.
        let accepted = scored.iter().filter(|c| c.0 >= MNN_ACCEPT).count().min(neighbors);
        let keep = accepted.max(FLOOR.min(scored.len()));
        for (rank, &(score, j, p, s)) in scored.iter().take(keep).enumerate() {
            pairs.insert(p);
            added += 1;
            if rank >= accepted { floor_added += 1; }
            retrieval.push(serde_json::json!({"body":ids[i],"neighbor":ids[j],"mnn":score,"similarity":s,"floor":rank>=accepted}));
        }
    }
    let report = serde_json::json!({"enabled":true,"method":VERSION,
        "words":words,"bodies":m,"indexed_features":counts.iter().sum::<usize>(),
        "training_descriptors":samples.len(),"neighbors_per_body":neighbors,"diversity_window":window,
        "candidate_pool":pool,"mnn_features":MNN_FEATURES,"mnn_accept":MNN_ACCEPT,"floor":FLOOR,
        "base_pairs":base.len(),"temporal_pairs":temporal,"temporal_gated_tested":gated.len(),
        "temporal_gated_kept":gated_kept,"retrieval_tested":tested,"added_pairs":added,
        "floor_pairs":floor_added,"total_pairs":pairs.len(),"cache_hit":false,
        "seconds":start.elapsed().as_secs_f64(),"retrieval":retrieval});
    Ok((pairs.into_iter().collect(), report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feature(d: [f32; D]) -> Feature {
        Feature { loma: true, sensor: 1, id: 0, u: 0., v: 0., scale: 1., angle: 0., response: 1., rgb: [0; 3],
            descriptor: std::array::from_fn(|j| half::f16::from_f32(d[j])) }
    }
    fn random_unit(rng: &mut Rng) -> [f32; D] {
        let mut d: [f32; D] = std::array::from_fn(|_| rng.uniform() as f32 - 0.5);
        let n = d.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut d { *v /= n; }
        d
    }

    #[test]
    fn mnn_counts_shared_descriptors_only() {
        let mut rng = Rng(7);
        let shared: Vec<_> = (0..40).map(|_| random_unit(&mut rng)).collect();
        let a: Vec<_> = shared.iter().copied().chain((0..200).map(|_| random_unit(&mut rng))).collect();
        let b: Vec<_> = (0..200).map(|_| random_unit(&mut rng)).chain(shared.iter().copied()).collect();
        let other: Vec<_> = (0..240).map(|_| random_unit(&mut rng)).collect();
        assert_eq!(mnn(&a, &b), 40);
        assert!(mnn(&a, &other) < MNN_ACCEPT);
        assert_eq!(mnn(&a[..3], &b), 0);
    }

    #[test]
    fn plan_gates_long_gaps_and_retrieves_revisits() {
        // 24 frames along a loop: frames i and 25-i see the same place (frame 7 sees nothing).
        let mut rng = Rng(11);
        let places: Vec<Vec<[f32; D]>> = (0..12).map(|_| (0..300).map(|_| random_unit(&mut rng)).collect()).collect();
        let n = 24u32;
        let data: BTreeMap<u32, Vec<Feature>> = (1..=n).map(|id| {
            let place = ((id - 1).min(n - id)) as usize;
            let noise: Vec<_> = (0..100).map(|_| random_unit(&mut rng)).collect();
            // Frame 7 is blurred beyond recognition: it shares nothing with any other frame.
            if id == 7 { return (id, (0..400).map(|_| feature(random_unit(&mut rng))).collect()); }
            (id, places[place].iter().chain(&noise).map(|&d| feature(d)).collect())
        }).collect();
        let scene = Scene { schema_version: 1, kind: "pinhole".into(), image_root: ".".into(), mask_root: None,
            sensors: vec![], frames: (1..=n).map(|id| crate::scene::Frame { id, order: id - 1, views: vec![] }).collect(),
            ring_layout: None, ring_pitch_deg: None };
        let base: Vec<[u32; 2]> = (1..=n).flat_map(|a| (a + 1..=n).filter(move |b| (b - a).is_power_of_two() && b - a <= 64).map(move |b| [a, b])).collect();
        let (pairs, report) = plan(&scene, &data, &base, 2, 0, || Ok(())).unwrap();
        // Short gaps always survive; no gap-8/16 pair sees the same place, so none passes MNN.
        assert!(pairs.contains(&[1, 2]) && pairs.contains(&[1, 5]));
        let short = base.iter().filter(|p| p[1] - p[0] <= 4).count();
        assert_eq!(report["temporal_pairs"], short);
        assert_eq!(report["temporal_gated_kept"], 0);
        assert_eq!(report["temporal_gated_tested"], base.len() - short);
        // Frames 9 and 16 share place 8 (gap 7, not temporal).
        assert!(pairs.contains(&[9, 16]), "revisit retrieved");
        assert!(pairs.contains(&[1, 24]), "loop closure retrieved");
        // Every body keeps at least FLOOR retrieved links, even one that resembles nothing.
        let rows = report["retrieval"].as_array().unwrap();
        for id in 1..=n {
            assert!(rows.iter().filter(|r| r["body"] == id).count() >= FLOOR, "body {id} floor");
        }
        assert_eq!(report["method"], VERSION);
        let (again, _) = plan(&scene, &data, &base, 2, 0, || Ok(())).unwrap();
        assert_eq!(pairs, again, "deterministic");
    }
}
