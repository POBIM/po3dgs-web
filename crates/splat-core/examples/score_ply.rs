//! Scores finished models on the photos `--holdout-every 8` keeps out of training, so that
//! models of the web and desktop trainers, at any photo size, are measured the same way.
//!
//! score_ply <dataset> <max_dim> <out dir or -> <model.ply>...
use splat_core::dataset::{ColmapBytes, parse_colmap_memory};
use splat_core::model::splats::{SplatRenderMode, TextureMode, render_splats};
use splat_core::rendering::Splats;
use std::{collections::HashMap, path::Path};

/// Splats of a binary `.ply`; properties are found by name.
fn read_ply(path: &str, device: &burn::tensor::Device) -> Splats {
    let bytes = std::fs::read(path).unwrap();
    let end = bytes.windows(11).position(|w| w == b"end_header\n").expect("a PLY header") + 11;
    let header = std::str::from_utf8(&bytes[..end]).unwrap();
    let count: usize = header.lines().find_map(|l| l.strip_prefix("element vertex ")).unwrap().trim().parse().unwrap();
    let names: Vec<&str> = header.lines().filter_map(|l| l.strip_prefix("property float ")).collect();
    let at = |name: &str| names.iter().position(|n| *n == name).unwrap_or_else(|| panic!("no {name}"));
    let floats: Vec<f32> = bytes[end..][..count * names.len() * 4].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let pick = |columns: Vec<usize>| floats.chunks_exact(names.len()).flat_map(|row| columns.iter().map(|&c| row[c]).collect::<Vec<_>>()).collect::<Vec<f32>>();
    let rest = names.iter().filter(|n| n.starts_with("f_rest_")).count() / 3;
    let mut sh: Vec<usize> = (0..3).map(|c| at(&format!("f_dc_{c}"))).collect();
    for k in 0..rest { sh.extend((0..3).map(|c| at(&format!("f_rest_{}", c * rest + k)))); }
    Splats::from_raw(pick(["x", "y", "z"].map(at).to_vec()), pick((0..4).map(|i| at(&format!("rot_{i}"))).collect()),
        pick((0..3).map(|i| at(&format!("scale_{i}"))).collect()), pick(sh), pick(vec![at("opacity")]), SplatRenderMode::Default, device)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (root, max_dim, out) = (Path::new(&a[1]), a[2].parse().unwrap(), &a[3]);
    let mut names: Vec<_> = std::fs::read_dir(root.join("images")).unwrap().map(|e| e.unwrap().file_name()).collect();
    names.sort();
    let files = |dir: &str| -> HashMap<String, Vec<u8>> {
        names.iter().skip(4).step_by(8).filter_map(|n| {
            let path = root.join(dir).join(n);
            let bytes = std::fs::read(&path).or_else(|_| std::fs::read(path.with_extension("png"))).ok()?;
            Some((n.to_str().unwrap().to_owned(), bytes))
        }).collect()
    };
    let read = |n: &str| std::fs::read(root.join("sparse/0").join(n)).unwrap();
    let (image_files, mask_files) = (files("images"), files("masks"));
    let data = parse_colmap_memory(ColmapBytes {
        cameras: &read("cameras.bin"), cameras_is_text: false, images: &read("images.bin"), images_is_text: false,
        points3d: &read("points3D.bin"), points3d_is_text: false, image_files: &image_files, mask_files: &mask_files, max_dim, store: Default::default(),
    }, 0).unwrap();
    println!("{} held-out views at {}x{}, {} masks", data.views.len(), data.views[0].width, data.views[0].height, mask_files.len());
    futures_lite::future::block_on(async {
        let device = splat_core::initialize().await.unwrap().device;
        for path in &a[4..] {
            let splats = read_ply(path, &device);
            let score = splat_core::training::score_views(&splats, &data.views).await.unwrap();
            println!("RESULT {path} splats {} {score}", splats.num_splats());
            if out == "-" { continue; }
            let dir = Path::new(out).join(Path::new(path).file_stem().unwrap());
            std::fs::create_dir_all(&dir).unwrap();
            for v in &data.views {
                let (image, _) = render_splats(splats.clone(), &v.camera, glam::uvec2(v.width, v.height), glam::Vec3::ZERO, None, TextureMode::Float).await;
                let pixels = image.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap();
                let rgb = pixels.chunks_exact(4).flat_map(|p| [0, 1, 2].map(|c| (p[c].clamp(0., 1.) * 255.).round() as u8)).collect();
                image::RgbImage::from_raw(v.width, v.height, rgb).unwrap().save(dir.join(Path::new(&v.name).with_extension("png"))).unwrap();
            }
        }
    });
}
