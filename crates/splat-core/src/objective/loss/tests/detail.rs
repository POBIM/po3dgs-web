//! The detail term against its definition written with single tensor operations.
use crate::dataset::manifest::kept_pairs;
use crate::objective::loss::{
    ImageLossConfig, growth_error_map_with_edges, image_loss, image_loss_partials, image_loss_partials_and_growth,
};
use burn::tensor::{Int, Tensor, TensorData};

/// Mean, over the pairs of neighbouring kept pixels and RGB, of how far the errors differ.
fn reference(prediction: Tensor<3>, packed: Tensor<2, Int>, masked: bool) -> Tensor<1> {
    let [h, w, _] = prediction.dims();
    let gt = crate::objective::loss::unpack_gt_rgb(packed.clone(), None);
    let gt = crate::rendering::burn_glue::match_backend(gt, &prediction);
    let error = prediction.slice([0..h, 0..w, 0..3]) - gt;
    let keep = if masked {
        packed
            .bitwise_right_shift_scalar(24)
            .bitwise_and_scalar(255)
            .equal_elem(255)
            .float()
    } else {
        Tensor::ones([h, w], &error.device().inner())
    };
    let keep = crate::rendering::burn_glue::match_backend(keep, &error);
    let mut numerator = error.clone().sum() * 0.;
    let mut denominator = Tensor::<1>::zeros([1], &error.device());
    for axis in 0..2 {
        let extent = if axis == 0 { h } else { w };
        if extent < 2 {
            continue;
        }
        let mut a = [0..h, 0..w, 0..3];
        let mut b = a.clone();
        a[axis] = 1..extent;
        b[axis] = 0..extent - 1;
        let pair = keep.clone().slice([a[0].clone(), a[1].clone()])
            * keep.clone().slice([b[0].clone(), b[1].clone()]);
        let shape = pair.dims();
        denominator = denominator + pair.clone().sum() * 3.;
        numerator = numerator
            + ((error.clone().slice(a) - error.clone().slice(b)).abs()
                * pair.reshape([shape[0], shape[1], 1]))
            .sum();
    }
    numerator / denominator.clamp_min(1.)
}


fn config(masked: bool, detail_weight: f32) -> ImageLossConfig {
    ImageLossConfig {
        window_mask: masked,
        l1_weight: 0.8,
        ssim_weight: -0.2,
        composite_bg: None,
        mask: masked,
        alpha_weight: if masked { 0.1 } else { 0. },
        detail_weight,
    }
}

async fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data_async().await.unwrap().try_into_vec::<f32>().unwrap()
}

#[tokio::test]
async fn detail_term_matches_its_definition() {
    let d: burn::tensor::Device = crate::gpu::test_helpers::test_device().await.into();
    // Both sides of a loss tile's edge, and a size the tiles do not divide.
    for (h, w, masked) in [(2usize, 2usize, false), (37, 53, false), (37, 53, true), (48, 32, true), (1, 20, false)] {
        let pixels: Vec<i32> = (0..h * w)
            .map(|i| {
                let alpha = if !masked { 255 } else { [255, 255, 255, 255, 255, 128, 64, 0][(i / 5 * 7919) % 8] };
                i32::from_le_bytes([(i * 37 % 251) as u8, (i * 91 % 241) as u8, (i * 13 % 239) as u8, alpha])
            })
            .collect();
        let pairs = kept_pairs(&pixels, w);
        if !masked {
            assert_eq!(pairs, (2 * h * w - h - w) as f32);
        }
        let packed = Tensor::<2, Int>::from_data(TensorData::new(pixels, [h, w]), &d);
        let colours: Vec<f32> = (0..h * w * 4).map(|i| ((i * 7907) % 997) as f32 / 997.).collect();
        let pred = || {
            Tensor::<3>::from_data(TensorData::new(colours.clone(), [h, w, 4]), &d.clone().autodiff()).require_grad()
        };
        let (a, b) = (pred(), pred());
        let fused = image_loss(a.clone(), packed.clone(), config(masked, 0.05 / (3. * pairs).max(1.)));
        let split = image_loss(b.clone(), packed.clone(), config(masked, 0.)) + reference(b.clone(), packed.clone(), masked) * 0.05;
        let (x, y) = (values(fused.clone().inner()).await[0], values(split.clone().inner()).await[0]);
        assert!((x - y).abs() < 2e-6, "{h}x{w} masked {masked}: loss {x} != {y}");
        let a = values(a.grad(&fused.backward()).unwrap()).await;
        let b = values(b.grad(&split.backward()).unwrap()).await;
        let largest = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (i, (a, b)) in a.iter().zip(&b).enumerate() {
            assert!((a - b).abs() <= 1e-4 * largest, "{h}x{w} masked {masked} gradient {i}: {a} != {b}");
        }

        // The growth error map of the joint pass is the one of its own kernel, and asking for
        // it changes neither the partial sums nor the gradient. Untracked images work as well.
        let cfg = config(masked, 0.05 / (3. * pairs).max(1.));
        let (a, b) = (pred(), pred());
        let (joint, map) = image_loss_partials_and_growth(a.clone(), packed.clone(), cfg, 2.);
        let alone = image_loss_partials(b.clone(), packed.clone(), cfg);
        let (_, untracked) = image_loss_partials_and_growth(a.clone().inner(), packed.clone(), cfg, 2.);
        let own = values(growth_error_map_with_edges(a.clone().inner(), packed, cfg, 2.)).await;
        for map in [values(map.inner()).await, values(untracked).await] {
            for (i, (a, b)) in map.iter().zip(&own).enumerate() {
                assert!((a - b).abs() <= 1e-5 * b.abs().max(1.), "{h}x{w} masked {masked} growth {i}: {a} != {b}");
            }
        }
        assert_eq!(values(joint.clone().inner()).await, values(alone.clone().inner()).await);
        let a = values(a.grad(&joint.sum().backward()).unwrap()).await;
        assert_eq!(a, values(b.grad(&alone.sum().backward()).unwrap()).await);
    }
}

/// The blur of the last rows reaches beyond the image. Buffers are recycled, and behind the end of
/// one may be anything: a packed photo read as floats is NaN wherever it is opaque and bright.
#[tokio::test]
async fn nothing_behind_the_image_reaches_the_gradient() {
    let d: burn::tensor::Device = crate::gpu::test_helpers::test_device().await.into();
    for (h, w) in [(1usize, 20usize), (30, 40), (37, 53)] {
        let packed = Tensor::<2, Int>::from_data(
            TensorData::new((0..h * w).map(|i| i as i32 * 7919 | 0xff00_0000u32 as i32).collect::<Vec<_>>(), [h, w]), &d);
        let colours: Vec<f32> = (0..h * w * 4).map(|i| ((i * 7907) % 997) as f32 / 997.).collect();
        for _ in 0..8 {
            // Every size the loss may ask for, full of NaN and given back.
            let sizes = [9 * h * w, 9 * h * w + 3, 9 * h * w + 64, 10 * h * w];
            let old: Vec<Tensor<1>> = sizes.iter().flat_map(|n| (0..3).map(|_| Tensor::full([*n], f32::NAN, &d))).collect();
            for t in &old { let _ = values(t.clone().slice([0..1])).await; }
            drop(old);
            let p = Tensor::<3>::from_data(TensorData::new(colours.clone(), [h, w, 4]), &d.clone().autodiff()).require_grad();
            let loss = image_loss(p.clone(), packed.clone(), config(false, 0.));
            let gradient = values(p.grad(&loss.backward()).unwrap()).await;
            let bad = gradient.iter().filter(|v| !v.is_finite()).count();
            assert_eq!(bad, 0, "{h}x{w}: {bad} of {} values are not finite", gradient.len());
        }
    }
}
