//! Cross-backend autograd verification: identical reverse-mode `Tape<B>` training
//! on Apple Silicon `MetalBackend` vs. reference `CpuBackend`.

use as_autograd::{Tape, verify_gradients};
use as_metal::MetalBackend;
use as_tensor::{Backend, CpuBackend, Tensor};

fn run_mlp_backward<B: Backend>(backend: B) -> (f32, Tensor<B>, Tensor<B>) {
    let mut tape = Tape::<B>::new();
    let x = tape.var(
        Tensor::from_f32_on(
            &[0.5, -1.2, 0.8, 0.3, -0.4, 1.5, -0.7, 0.9],
            vec![2, 4],
            backend.clone(),
        )
        .unwrap(),
        false,
    );
    let w1 = tape.var(
        Tensor::from_f32_on(
            &[
                0.2, -0.3, 0.5, 0.1, -0.4, 0.6, -0.1, 0.2, 0.3, 0.4, -0.5, 0.2,
            ],
            vec![4, 3],
            backend.clone(),
        )
        .unwrap(),
        true,
    );
    let b1 = tape.var(
        Tensor::from_f32_on(&[0.1, -0.2, 0.05], vec![1, 3], backend.clone()).unwrap(),
        true,
    );
    let w2 = tape.var(
        Tensor::from_f32_on(&[0.7, -0.6, 0.4], vec![3, 1], backend).unwrap(),
        true,
    );

    let h1 = tape.matmul(x, w1).unwrap();
    let h1b = tape.add(h1, b1).unwrap();
    let act = tape.relu(h1b).unwrap();
    let out = tape.matmul(act, w2).unwrap();
    let sq = tape.powf(out, 2.0).unwrap();
    let loss = tape.mean(sq).unwrap();

    let loss_val = tape.value(loss).unwrap().to_f32_vec().unwrap()[0];
    let grads = tape.backward(loss).unwrap();
    (
        loss_val,
        grads.get(w1).unwrap().clone(),
        grads.get(w2).unwrap().clone(),
    )
}

#[test]
fn metal_autograd_matches_cpu_reference() {
    let Ok(metal) = MetalBackend::new() else {
        // Non-macOS or headless host without Metal GPU.
        return;
    };

    let (cpu_loss, cpu_gw1, cpu_gw2) = run_mlp_backward(CpuBackend::new());
    let (gpu_loss, gpu_gw1, gpu_gw2) = run_mlp_backward(metal);

    assert!(
        (cpu_loss - gpu_loss).abs() < 1e-4,
        "loss mismatch: cpu={cpu_loss}, metal={gpu_loss}"
    );
    let r1 = verify_gradients(&gpu_gw1, &cpu_gw1, 1e-4, 1e-3).unwrap();
    assert!(r1.passed, "Metal vs CPU dW1 mismatch: {r1:?}");
    let r2 = verify_gradients(&gpu_gw2, &cpu_gw2, 1e-4, 1e-3).unwrap();
    assert!(r2.passed, "Metal vs CPU dW2 mismatch: {r2:?}");
}
