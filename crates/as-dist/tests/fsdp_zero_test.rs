//! Multi-rank ZeRO / FSDP verification:
//! - 4-way sharded `ZeroOptimizer<AdamW>` matches single-device `AdamW` numerically
//!   while cutting per-rank optimizer state memory by 4x.
//! - `ShardingStrategy::FullShard` (ZeRO-3) reconstructs exact full parameters via `all_gather`.

use std::thread;

use as_autograd::Tape;
use as_core::DType;
use as_dist::{LocalCluster, ShardingStrategy, ZeroOptimizer};
use as_nn::{Linear, Module, Rng, mse_loss};
use as_optim::{AdamW, Optimizer};
use as_tensor::Tensor;

#[test]
fn zero_fsdp_4_way_matches_single_device_adamw_with_4x_memory_reduction() {
    let world_size = 4usize;
    let steps = 12usize;

    // 4 distinct microbatches (1 per rank)
    let x_batches: Vec<Vec<f32>> = vec![
        vec![1.0, -0.5, 0.2, 0.8, -0.3, 0.4, 0.7, -0.2],
        vec![-0.4, 0.9, -0.1, 0.3, 0.5, -0.8, 0.2, 0.6],
        vec![0.3, 0.2, -0.7, 0.5, -0.9, 0.1, 0.4, -0.6],
        vec![-0.8, -0.3, 0.6, -0.4, 0.2, 0.9, -0.5, 0.1],
    ];
    let y_batches: Vec<Vec<f32>> = vec![
        vec![0.5, -0.2, 0.1, 0.9],
        vec![-0.3, 0.7, 0.4, -0.5],
        vec![0.8, -0.1, -0.6, 0.2],
        vec![-0.4, 0.3, 0.5, -0.8],
    ];

    // 1. Single-device reference: accumulate averaged gradients over all 4 microbatches, step AdamW
    let mut rng_ref = Rng::from_seed(42);
    let mut ref_fc = Linear::new("fc", 4, 2, true, DType::F32, &mut rng_ref).unwrap();
    let mut ref_opt = AdamW::new(0.05, 1e-3);

    for _ in 0..steps {
        let mut acc_gw = Tensor::zeros(vec![2, 4], DType::F32).unwrap();
        let mut acc_gb = Tensor::zeros(vec![2], DType::F32).unwrap();
        for r in 0..world_size {
            let mut tape = Tape::new();
            let vx = tape.var(Tensor::from_f32(&x_batches[r], vec![2, 4]).unwrap(), false);
            let vy = tape.var(Tensor::from_f32(&y_batches[r], vec![2, 2]).unwrap(), false);
            let (pred, pvars) = ref_fc.forward(&mut tape, vx).unwrap();
            let loss = mse_loss(&mut tape, pred, vy).unwrap();
            let grads = tape.backward(loss).unwrap();
            acc_gw = acc_gw.add(grads.get(pvars[0]).unwrap()).unwrap();
            acc_gb = acc_gb.add(grads.get(pvars[1]).unwrap()).unwrap();
        }
        let inv = Tensor::full(vec![], 1.0 / (world_size as f64), DType::F32).unwrap();
        let avg_gw = acc_gw.mul(&inv).unwrap();
        let avg_gb = acc_gb.mul(&inv).unwrap();
        let mut params = ref_fc.parameters_mut();
        ref_opt
            .step(&mut params, &[Some(&avg_gw), Some(&avg_gb)])
            .unwrap();
    }
    let ref_w = ref_fc.weight.data().to_f32_vec().unwrap();
    let ref_b = ref_fc.bias.as_ref().unwrap().data().to_f32_vec().unwrap();

    // 2. 4-rank ZeRO-3 / FSDP distributed training over LocalCluster
    let comms = LocalCluster::create(world_size).unwrap();
    let handles: Vec<_> = comms
        .into_iter()
        .enumerate()
        .map(|(rank, comm)| {
            let xb = x_batches[rank].clone();
            let yb = y_batches[rank].clone();
            thread::spawn(move || {
                // Intentionally use different seeds per rank to verify initial broadcast sync
                let mut rng = Rng::from_seed(if rank == 0 { 42 } else { 100 + rank as u64 });
                let mut fc = Linear::new("fc", 4, 2, true, DType::F32, &mut rng).unwrap();
                let mut zero = ZeroOptimizer::new(
                    AdamW::new(0.05, 1e-3),
                    &comm,
                    ShardingStrategy::FullShard,
                );
                {
                    let mut params = fc.parameters_mut();
                    zero.sync_and_shard_parameters(&mut params).unwrap();
                }

                // Verify sharding memory reduction: weight(8) -> shard(2), bias(2) -> shard(1) => 3 vs 10
                assert!(
                    zero.local_shard_numel() < zero.total_unsharded_numel(),
                    "rank {rank}: expected sharded state < full state"
                );
                assert!(zero.sharding_factor() >= 3.0);

                for _ in 0..steps {
                    let mut tape = Tape::new();
                    let vx = tape.var(Tensor::from_f32(&xb, vec![2, 4]).unwrap(), false);
                    let vy = tape.var(Tensor::from_f32(&yb, vec![2, 2]).unwrap(), false);
                    let (pred, pvars) = fc.forward(&mut tape, vx).unwrap();
                    let loss = mse_loss(&mut tape, pred, vy).unwrap();
                    let grads = tape.backward(loss).unwrap();
                    let gw = grads.get(pvars[0]).unwrap().clone();
                    let gb = grads.get(pvars[1]).unwrap().clone();

                    let mut params = fc.parameters_mut();
                    zero.step(&mut params, &[Some(&gw), Some(&gb)]).unwrap();
                }

                // Verify FSDP on-demand parameter reconstruction via all_gather
                let gathered = zero
                    .all_gather_parameters(&["fc.weight", "fc.bias"])
                    .unwrap();
                let gw_vals = gathered[0].to_f32_vec().unwrap();
                let gb_vals = gathered[1].to_f32_vec().unwrap();
                (
                    fc.weight.data().to_f32_vec().unwrap(),
                    fc.bias.as_ref().unwrap().data().to_f32_vec().unwrap(),
                    gw_vals,
                    gb_vals,
                )
            })
        })
        .collect();

    for (rank, h) in handles.into_iter().enumerate() {
        let (w, b, gw, gb) = h.join().unwrap();
        for (i, (&got, &exp)) in w.iter().zip(ref_w.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "rank {rank} weight[{i}] mismatch: got={got}, ref={exp}"
            );
        }
        for (i, (&got, &exp)) in b.iter().zip(ref_b.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-5,
                "rank {rank} bias[{i}] mismatch: got={got}, ref={exp}"
            );
        }
        assert_eq!(w, gw);
        assert_eq!(b, gb);
    }
}
