// SPDX-License-Identifier: Apache-2.0
// Adapted from POMap src/matching.rs (f4d9086); see NOTICE.
use crate::{
    features::{self, Feature},
    geometry::Verification,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Match {
    pub a: usize,
    pub b: usize,
    pub distance: f32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pair {
    /// Native first-pass accepted correspondences, before guided expansion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_matches: Option<Vec<Match>>,
    pub a: u32,
    pub b: u32,
    pub proposal: String,
    pub matches: Vec<Match>,
    pub verification: Verification,
}
fn distance(a: &Feature, b: &Feature) -> f32 {
    a.descriptor
        .iter()
        .zip(&b.descriptor)
        .map(|(a, b)| (a.to_f32() - b.to_f32()) * (a.to_f32() - b.to_f32()))
        .sum()
}
/// Match to 3D point identities using the closest observed descriptor per point.
/// A second observation of the same point must not become the ratio competitor.
pub fn exact_points(a: &[Feature], points: &[Vec<&Feature>], ratio: f32) -> Result<Vec<Match>> {
    ensure!(
        a.iter().all(|f| !f.loma) && points.iter().flatten().all(|f| !f.loma),
        "SIFT point fallback rejects LoMa descriptors"
    );
    ensure!(ratio > 0. && ratio < 1., "invalid point ratio");
    ensure!(
        points.iter().all(|p| !p.is_empty())
            && a.iter()
                .chain(points.iter().flatten().copied())
                .all(|f| f.descriptor.iter().all(|v| v.is_finite())),
        "invalid point descriptors"
    );
    if points.len() < 2 {
        return Ok(vec![]);
    }
    use rayon::prelude::*;
    let chunk = a.len().div_ceil(rayon::current_num_threads()).max(1);
    let partials: Vec<_> = a
        .par_chunks(chunk)
        .enumerate()
        .map(|(batch, queries)| -> Result<_> {
            let mut top = vec![(f32::INFINITY, usize::MAX, f32::INFINITY); queries.len()];
            let mut reverse = vec![(f32::INFINITY, usize::MAX, false); points.len()];
            // Bounded per-worker summaries; preserve original distance and tie semantics.
            for (i, query) in queries.iter().enumerate() {
                ensure!(
                    !features::STOP.load(std::sync::atomic::Ordering::Relaxed),
                    "interrupted"
                );
                for (j, observations) in points.iter().enumerate() {
                    let d = observations
                        .iter()
                        .map(|f| distance(query, f))
                        .fold(f32::INFINITY, f32::min);
                    if d < top[i].0 {
                        top[i] = (d, j, top[i].0);
                    } else if d < top[i].2 {
                        top[i].2 = d;
                    }
                    if d < reverse[j].0 {
                        reverse[j] = (d, batch * chunk + i, false);
                    } else if d == reverse[j].0 {
                        reverse[j].2 = true;
                    }
                }
            }
            Ok((top, reverse))
        })
        .collect::<Result<_>>()?;
    let mut top = Vec::with_capacity(a.len());
    let mut reverse = vec![(f32::INFINITY, usize::MAX, false); points.len()];
    for (rows, columns) in partials {
        top.extend(rows);
        for (best, candidate) in reverse.iter_mut().zip(columns) {
            if candidate.0 < best.0 {
                *best = candidate;
            } else if candidate.0 == best.0 {
                best.2 = true;
            }
        }
    }
    Ok(top
        .iter()
        .enumerate()
        .filter_map(|(i, &(d, j, second))| {
            (second > 0. && d < ratio * ratio * second && reverse[j].1 == i && !reverse[j].2)
                .then_some(Match {
                    a: i,
                    b: j,
                    distance: d,
                })
        })
        .collect())
}
#[derive(Serialize)]
pub struct Health {
    pub components: Vec<Vec<u32>>,
    pub weak: Vec<u32>,
    pub translational_pairs: usize,
}
pub fn health(ids: &[u32], pairs: &[Pair]) -> Health {
    let mut neighbors: BTreeMap<_, BTreeSet<u32>> =
        ids.iter().map(|&id| (id, BTreeSet::new())).collect();
    let mut translational = 0;
    for p in pairs {
        if p.verification.label == "valid_translation" {
            neighbors.get_mut(&p.a).unwrap().insert(p.b);
            neighbors.get_mut(&p.b).unwrap().insert(p.a);
            translational += 1;
        }
    }
    let weak = ids
        .iter()
        .copied()
        .filter(|id| neighbors[id].len() < 2)
        .collect();
    let mut visited = BTreeSet::new();
    let mut components = Vec::new();
    for &id in ids {
        if !visited.insert(id) {
            continue;
        }
        let mut stack = vec![id];
        let mut component = vec![id];
        while let Some(v) = stack.pop() {
            for &n in &neighbors[&v] {
                if visited.insert(n) {
                    stack.push(n);
                    component.push(n)
                }
            }
        }
        component.sort();
        components.push(component);
    }
    Health {
        components,
        weak,
        translational_pairs: translational,
    }
}
