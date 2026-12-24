// SPDX-License-Identifier: Apache-2.0
//! Replays what a browser told the mapper, without photos and networks.
//!
//! ```text
//! RAYON_NUM_THREADS=1 cargo run --release -p pomap-core --example tape -- TAPE [--out DIR] [--pairs]
//! ```
//!
//! Without RAYON_NUM_THREADS all cores work. Reported: the time of every step, the numbers of the model and a
//! hash of its files, which stays the same as long as the result does. `--pairs` lists the slowest pairs.
use anyhow::{Context, Result, bail};
use pomap_core::{ImageInput, Options, Session, colmap::Lens};
use std::{collections::BTreeMap, fs, hash::{DefaultHasher, Hash, Hasher}, path::Path, time::Instant};

enum Arg {
    Floats(Vec<f32>),
    Words(Vec<u32>),
    Bytes(Vec<u8>),
    Json(serde_json::Value),
}

impl Arg {
    fn floats(&self) -> &[f32] {
        if let Self::Floats(v) = self { v } else { &[] }
    }
    fn words(&self) -> &[u32] {
        if let Self::Words(v) = self { v } else { &[] }
    }
    fn bytes(&self) -> &[u8] {
        if let Self::Bytes(v) = self { v } else { &[] }
    }
    fn number(&self) -> Option<f64> {
        if let Self::Json(v) = self { v.as_f64() } else { None }
    }
    fn index(&self) -> usize {
        self.number().unwrap_or(-1.) as usize
    }
    fn json(&self) -> &serde_json::Value {
        if let Self::Json(v) = self { v } else { &serde_json::Value::Null }
    }
}

/// Every call: its name, the number of arguments, then each argument with a tag.
struct Tape<'a>(&'a [u8]);

impl<'a> Tape<'a> {
    fn word(&mut self) -> u32 {
        let (head, rest) = self.0.split_at(4);
        self.0 = rest;
        u32::from_le_bytes(head.try_into().unwrap())
    }
    fn block(&mut self) -> &'a [u8] {
        let length = self.word() as usize;
        let (head, rest) = self.0.split_at(length);
        self.0 = rest;
        head
    }
    fn next(&mut self) -> Result<Option<(&'a str, Vec<Arg>)>> {
        if self.0.is_empty() {
            return Ok(None);
        }
        let name = std::str::from_utf8(self.block())?;
        let args = (0..self.word())
            .map(|_| {
                let four = |b: &[u8]| -> [u8; 4] { b.try_into().unwrap() };
                Ok(match self.block() {
                    b"f" => Arg::Floats(self.block().chunks_exact(4).map(|b| f32::from_le_bytes(four(b))).collect()),
                    b"u" => Arg::Words(self.block().chunks_exact(4).map(|b| u32::from_le_bytes(four(b))).collect()),
                    b"b" => Arg::Bytes(self.block().to_vec()),
                    json => Arg::Json(serde_json::from_slice(json.get(1..).context("empty argument")?)?),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Some((name, args)))
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bytes = fs::read(args.first().context("TAPE is missing")?)?;
    let mut tape = Tape(&bytes);
    let mut session = Session::new(Options::default())?;
    let (mut spent, mut pairs) = (BTreeMap::<&str, (usize, f64)>::new(), vec![]);
    let list = args.iter().any(|a| a == "--pairs");
    // The recording build may have placed the photos a little differently, and so planned other pairs.
    let mut unplanned = 0;
    let mut planned = |done: Result<()>| match done {
        Err(e) if e.to_string().ends_with("was not planned") => Ok(unplanned += 1),
        done => done,
    };
    while let Some((name, a)) = tape.next()? {
        let started = Instant::now();
        match name {
            "addImage" => {
                session.add_image(&ImageInput {
                    name: a[0].json().as_str().context("name")?,
                    width: a[1].index() as u32,
                    height: a[2].index() as u32,
                    focal_px: a.get(7).and_then(Arg::number),
                    keypoints: a[3].floats(),
                    scores: a[4].floats(),
                    descriptors: a[5].floats(),
                    rgb: a[6].bytes(),
                })?;
            }
            "addDenseKeypoints" => session.add_dense_keypoints(a[0].index(), a[1].floats(), a[2].bytes())?,
            "planPairs" => drop(session.plan_pairs()?),
            "addMatches" if !list => planned(session.queue_matches(a[0].index(), a[1].index(), a[2].words(), a[3].floats()))?,
            "addMatches" => {
                let inliers = session.add_matches(a[0].index(), a[1].index(), a[2].words(), a[3].floats())?;
                pairs.push((started.elapsed().as_secs_f64() * 1e3, a[0].index(), a[1].index(), a[3].floats().len(), inliers));
            }
            "reconstruct" => session.reconstruct(|_| true)?,
            "planFinePairs" => drop(session.plan_fine_pairs()?),
            "refine" => session.refine(|_| true)?,
            "planCompletion" => drop(session.plan_completion()?),
            "addCompletionMatches" => {
                let near = a[4].json().as_bool().context("near")?;
                planned(session.add_completion_matches(a[0].index(), a[1].index(), a[2].words(), a[3].floats(), near).map(drop))?;
            }
            "complete" => drop(session.complete()?),
            _ => bail!("unknown call {name}"),
        }
        let entry = spent.entry(name).or_default();
        *entry = (entry.0 + 1, entry.1 + started.elapsed().as_secs_f64());
    }
    for (name, (calls, seconds)) in &spent {
        println!("{name:<22} {calls:>5} calls {seconds:>8.2} s");
    }
    if unplanned > 0 {
        println!("{unplanned} pairs of the recording were not planned");
    }
    if list {
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (ms, a, b, matches, inliers) in pairs.iter().take(20) {
            println!("  pair {a}-{b}: {ms:.1} ms, {matches} matches, {inliers} fit");
        }
    }
    let files = session.export(Lens::Original)?;
    let mut hash = DefaultHasher::new();
    (&files.cameras, &files.images, &files.points3d).hash(&mut hash);
    let stats = session.stats()?;
    println!(
        "{} of {} cameras, {} points, {} observations, {:.4} px, {} of {} pairs, files {:016x}",
        stats.registered_images, stats.total_images, stats.num_points, stats.observations,
        stats.mean_reproj_error_px, stats.verified_pairs, stats.pairs, hash.finish(),
    );
    if let Some(at) = args.iter().position(|a| a == "--out") {
        let dir = Path::new(args.get(at + 1).context("--out needs a folder")?);
        fs::create_dir_all(dir)?;
        fs::write(dir.join("cameras.bin"), &files.cameras)?;
        fs::write(dir.join("images.bin"), &files.images)?;
        fs::write(dir.join("points3D.bin"), &files.points3d)?;
    }
    Ok(())
}
