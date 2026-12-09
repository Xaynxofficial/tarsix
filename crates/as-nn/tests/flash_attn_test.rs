//! Numerical verification of tiled FlashAttention-2 forward and recomputing backward
//! against exact `Tape` scaled dot-product attention.

use as_autograd::Tape;
use as_core::DType;
use as_nn::{
    FlashAttnConfig, Rng, flash_attention_backward, flash_attention_forward, softmax,
};
use as_tensor::Tensor;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn flash_attention_forward_and_backward_match_exact_reference() {
    let mut rng = Rng::from_seed(123);
    // Non-tile-aligned sequence length (seq=13, block=4) to exercise partial tiles
    let (batch, heads, seq, dim) = (2usize, 2usize, 13usize, 8usize);
    let n = batch * heads * seq * dim;
    let q_vals: Vec<f32> = (0..n).map(|_| rng.normal(0.0, 0.5) as f32).collect();
    let k_vals: Vec<f32> = (0..n).map(|_| rng.normal(0.0, 0.5) as f32).collect();
    let v_vals: Vec<f32> = (0..n).map(|_| rng.normal(0.0, 0.5) as f32).collect();
    let do_vals: Vec<f32> = (0..n).map(|_| rng.normal(0.0, 0.5) as f32).collect();

    let shape = vec![batch, heads, seq, dim];
    let q = Tensor::from_f32(&q_vals, shape.clone()).unwrap();
    let k = Tensor::from_f32(&k_vals, shape.clone()).unwrap();
    let v = Tensor::from_f32(&v_vals, shape.clone()).unwrap();
    let d_out = Tensor::from_f32(&do_vals, shape.clone()).unwrap();

    for causal in [false, true] {
        // 1. Reference exact attention via autograd Tape
        let mut tape = Tape::new();
        let vq = tape.var(q.clone(), true);
        let vk = tape.var(k.clone(), true);
        let vv = tape.var(v.clone(), true);
        let kt = tape.transpose(vk, 2, 3).unwrap();
        let scale = tape.var(Tensor::full(vec![], 1.0 / (dim as f64).sqrt(), DType::F32).unwrap(), false);
        let qk = tape.matmul(vq, kt).unwrap();
        let mut scores = tape.mul(qk, scale).unwrap();
        if causal {
            let mut mask = vec![0.0f32; seq * seq];
            for i in 0..seq {
                for j in (i + 1)..seq {
                    mask[i * seq + j] = -1e9;
                }
            }
            let mv = tape.var(Tensor::from_f32(&mask, vec![1, 1, seq, seq]).unwrap(), false);
            scores = tape.add(scores, mv).unwrap();
        }
        let attn = softmax(&mut tape, scores, 3).unwrap();
        let ref_out_v = tape.matmul(attn, vv).unwrap();
        let ref_out = tape.value(ref_out_v).unwrap().to_f32_vec().unwrap();

        // Scalar loss = sum(ref_out * d_out) so dLoss/d(ref_out) == d_out
        let vdo = tape.var(d_out.clone(), false);
        let prod = tape.mul(ref_out_v, vdo).unwrap();
        let loss = tape.sum(prod).unwrap();
        let grads = tape.backward(loss).unwrap();
        let ref_dq = grads.get(vq).unwrap().to_f32_vec().unwrap();
        let ref_dk = grads.get(vk).unwrap().to_f32_vec().unwrap();
        let ref_dv = grads.get(vv).unwrap().to_f32_vec().unwrap();

        // 2. Tiled FlashAttention-2 forward + recomputing backward
        let cfg = FlashAttnConfig {
            block_q: 4,
            block_kv: 4,
            causal,
        };
        let fwd = flash_attention_forward(&q, &k, &v, cfg).unwrap();
        let (dq, dk, dv) = flash_attention_backward(&q, &k, &v, &fwd, &d_out, cfg).unwrap();

        let err_o = max_abs_diff(&fwd.out.to_f32_vec().unwrap(), &ref_out);
        let err_dq = max_abs_diff(&dq.to_f32_vec().unwrap(), &ref_dq);
        let err_dk = max_abs_diff(&dk.to_f32_vec().unwrap(), &ref_dk);
        let err_dv = max_abs_diff(&dv.to_f32_vec().unwrap(), &ref_dv);

        assert!(err_o < 1e-4, "causal={causal} output mismatch: {err_o}");
        assert!(err_dq < 1e-4, "causal={causal} dQ mismatch: {err_dq}");
        assert!(err_dk < 1e-4, "causal={causal} dK mismatch: {err_dk}");
        assert!(err_dv < 1e-4, "causal={causal} dV mismatch: {err_dv}");
    }

    // 3. Verify BF16 mixed-precision forward pass preserves dtype
    let q_bf16 = q.to_dtype(DType::BF16).unwrap();
    let k_bf16 = k.to_dtype(DType::BF16).unwrap();
    let v_bf16 = v.to_dtype(DType::BF16).unwrap();
    let fwd_bf16 =
        flash_attention_forward(&q_bf16, &k_bf16, &v_bf16, FlashAttnConfig::default()).unwrap();
    assert_eq!(fwd_bf16.out.dtype(), DType::BF16);
}
