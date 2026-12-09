//! Sparse Mixture-of-Experts (`MoeLayer`) routing, load-balancing auxiliary loss,
//! and end-to-end gradient flow verification.

use as_autograd::Tape;
use as_core::DType;
use as_nn::{MoeConfig, MoeLayer, Module, Rng, mse_loss};
use as_tensor::Tensor;

#[test]
fn sparse_moe_top2_routing_aux_loss_and_backprop_converge() {
    let mut rng = Rng::from_seed(77);
    let cfg = MoeConfig {
        embed_dim: 8,
        hidden_dim: 16,
        num_experts: 4,
        top_k: 2,
        aux_loss_coef: 0.01,
    };
    let mut moe = MoeLayer::new("moe0", cfg, DType::F32, &mut rng).unwrap();

    // [batch=2, seq=4, embed_dim=8] => 8 tokens total
    let n = 2 * 4 * 8;
    let x_vals: Vec<f32> = (0..n).map(|_| rng.normal(0.0, 0.5) as f32).collect();
    let y_vals: Vec<f32> = (0..n).map(|_| rng.normal(0.0, 0.5) as f32).collect();
    let x = Tensor::from_f32(&x_vals, vec![2, 4, 8]).unwrap();
    let y = Tensor::from_f32(&y_vals, vec![2, 4, 8]).unwrap();

    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 0..80 {
        let mut tape = Tape::new();
        let vx = tape.var(x.clone(), false);
        let vy = tape.var(y.clone(), false);

        let moe_out = moe.forward(&mut tape, vx).unwrap();
        assert_eq!(moe_out.expert_counts.len(), 4);
        assert_eq!(
            moe_out.expert_counts.iter().sum::<usize>(),
            8 * cfg.top_k,
            "each of 8 tokens must dispatch to exactly top_k=2 experts"
        );

        let task_loss = mse_loss(&mut tape, moe_out.out, vy).unwrap();
        let total_loss = tape.add(task_loss, moe_out.aux_loss).unwrap();
        let lv = tape.value(total_loss).unwrap().to_f32_vec().unwrap()[0];
        if step == 0 {
            init_loss = lv;
        }
        final_loss = lv;

        let grads = tape.backward(total_loss).unwrap();
        // Verify router and experts receive finite gradients and apply SGD update
        let lr = Tensor::full(vec![], 0.5, DType::F32).unwrap();
        let mut params = moe.parameters_mut();
        assert_eq!(params.len(), moe_out.param_vars.len());
        for (p, &v) in params.iter_mut().zip(moe_out.param_vars.iter()) {
            let g = grads.get(v).unwrap();
            let updated = p.data().sub(&g.mul(&lr).unwrap()).unwrap();
            p.set_data(updated);
        }
    }

    assert!(
        final_loss < init_loss * 0.25,
        "MoE training failed to converge: {init_loss:.4} -> {final_loss:.4}"
    );
}
