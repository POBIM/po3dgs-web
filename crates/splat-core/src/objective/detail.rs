//! Independently weighted gradient matching; masked edges never become targets.
use burn::tensor::{Int, Tensor};

pub fn gradient_loss(prediction: Tensor<3>, packed: Tensor<2, Int>, masked: bool) -> Tensor<1> {
    let [h, w, _] = prediction.dims();
    let gt = super::loss::unpack_gt_rgb(packed.clone(), None);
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

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};
    #[tokio::test]
    async fn gradient_loss_masks_pairs_and_has_correct_derivative() {
        let d: Device = crate::gpu::test_helpers::test_device().await.into();
        let packed = Tensor::from_data(TensorData::new(vec![0xff000000u32 as i32; 4], [2, 2]), &d);
        let values = vec![
            0., 0., 0., 1., 0.2, 0.2, 0.2, 1., 0.4, 0.4, 0.4, 1., 0.6, 0.6, 0.6, 1.,
        ];
        let pred = Tensor::from_data(
            TensorData::new(values.clone(), [2, 2, 4]),
            &d.clone().autodiff(),
        )
        .require_grad();
        let loss = gradient_loss(pred.clone(), packed.clone(), true);
        let read = |t: Tensor<1>| async {
            t.into_data_async()
                .await
                .unwrap()
                .try_into_vec::<f32>()
                .unwrap()[0]
        };
        assert!((read(loss.clone().inner()).await - 0.3).abs() < 1e-6);
        let g = loss.backward();
        let grads = pred
            .grad(&g)
            .unwrap()
            .into_data_async()
            .await
            .unwrap()
            .try_into_vec::<f32>()
            .unwrap();
        assert!((grads[0] + 1. / 6.).abs() < 1e-6);
        assert_eq!(grads[3], 0.);
        let invalid = Tensor::from_data(TensorData::new(vec![0i32; 4], [2, 2]), &d);
        let pred = Tensor::from_data(TensorData::new(values, [2, 2, 4]), &d);
        assert_eq!(read(gradient_loss(pred, invalid, true)).await, 0.);
        let flat = Tensor::ones([2, 2, 4], &d) * 0.4;
        assert_eq!(read(gradient_loss(flat, packed, true)).await, 0.);
    }
}
