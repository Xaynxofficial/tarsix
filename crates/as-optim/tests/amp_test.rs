//! Automatic Mixed Precision (`GradScaler` + `MixedPrecisionOptimizer`) verification:
//! - Overflow (`NaN`/`Inf`) detection, step skipping, and dynamic scale backoff/growth.
//! - End-to-end `BF16` model training with `FP32` master weights converging cleanly.

use as_autograd::Tape;
use as_core::DType;
use as_nn::{Linear, Module, Rng, mse_loss};
use as_optim::{AdamW, GradScaler, MixedPrecisionOptimizer};
use as_tensor::Tensor;

#[test]
fn grad_scaler_handles_overflow_backoff_and_clean_growth() {
    let mut scaler = GradScaler::with_config(1024.0, 2.0, 0.5, 2).unwrap();

    // Infinite gradient triggers overflow detection
    let inf_grad = Tensor::from_f32(&[1.0, f32::INFINITY, 2.0], vec![3]).unwrap();
    let res = scaler.unscale_to_f32(&[Some(&inf_grad)]).unwrap();
    assert!(res.is_none());
    scaler.update(true);
    assert_eq!(scaler.scale(), 512.0);
    assert_eq!(scaler.skipped_steps(), 1);

    // Two clean steps trigger growth_factor = 2.0
    let ok_grad = Tensor::from_f32(&[512.0, -1024.0], vec![2]).unwrap();
    let unscaled = scaler.unscale_to_f32(&[Some(&ok_grad)]).unwrap().unwrap();
    let vals = unscaled[0].as_ref().unwrap().to_f32_vec().unwrap();
    assert!((vals[0] - 1.0).abs() < 1e-5);
    assert!((vals[1] + 2.0).abs() < 1e-5);

    scaler.update(false);
    assert_eq!(scaler.scale(), 512.0);
    scaler.update(false);
    assert_eq!(scaler.scale(), 1024.0);
}

#[test]
fn bf16_mixed_precision_training_with_fp32_master_weights_converges() {
    let mut rng = Rng::from_seed(99);
    // Compute layer stored in BF16!
    let mut fc = Linear::new("bf16_fc", 2, 1, true, DType::BF16, &mut rng).unwrap();
    assert_eq!(fc.weight.dtype(), DType::BF16);

    let mut amp_opt = MixedPrecisionOptimizer::new(
        AdamW::new(0.1, 0.0),
        GradScaler::with_config(16.0, 2.0, 0.5, 10).unwrap(),
    );

    // Target: y = 2 * x0 - 3 * x1 + 0.5 in BF16
    let x = Tensor::from_f32(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.5], vec![4, 2])
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let y = Tensor::from_f32(&[2.5, -2.5, -0.5, -3.0], vec![4, 1])
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();

    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 0..80 {
        let mut tape = Tape::new();
        let vx = tape.var(x.clone(), false);
        let vy = tape.var(y.clone(), false);
        let (pred, pvars) = fc.forward(&mut tape, vx).unwrap();
        let loss = mse_loss(&mut tape, pred, vy).unwrap();
        let loss_val = tape.value(loss).unwrap().to_dtype(DType::F32).unwrap().to_f32_vec().unwrap()[0];
        if step == 0 {
            init_loss = loss_val;
        }
        final_loss = loss_val;

        let scaled_loss = amp_opt.scale_loss(&mut tape, loss).unwrap();
        let grads = tape.backward(scaled_loss).unwrap();
        let g_owned: Vec<Tensor> = pvars
            .iter()
            .map(|&v| grads.get(v).unwrap().clone())
            .collect();
        let g_refs: Vec<Option<&Tensor>> = g_owned.iter().map(Some).collect();
        let mut params = fc.parameters_mut();
        let applied = amp_opt.step(&mut params, &g_refs).unwrap();
        assert!(applied);
    }

    assert_eq!(fc.weight.dtype(), DType::BF16);
    assert!(
        final_loss < 0.05 && final_loss < init_loss * 0.05,
        "BF16 AMP training failed to converge: {init_loss:.4} -> {final_loss:.4}"
    );
}
