//! Pipeline Parallelism (`1F1B` schedule, balanced layer partitioning, and multi-stage
//! forward/backward equivalence) verification.

use as_autograd::Tape;
use as_core::{DType, Result};
use as_dist::{
    PipelineStage, build_1f1b_schedule, partition_layers, peak_inflight_activations,
    pipeline_bubble_fraction, run_pipeline_step,
};
use as_nn::{Linear, Rng};
use as_tensor::Tensor;

struct LinearStage {
    layer: Linear,
}

struct SavedLinear {
    input: Tensor,
}

impl PipelineStage for LinearStage {
    type Saved = SavedLinear;

    fn forward_microbatch(&self, input: &Tensor) -> Result<(Tensor, Self::Saved)> {
        let wt = self.layer.weight.data().transpose(0, 1)?;
        let out = input.matmul(&wt)?;
        Ok((
            out,
            SavedLinear {
                input: input.clone(),
            },
        ))
    }

    fn backward_microbatch(
        &self,
        saved: Self::Saved,
        d_output: &Tensor,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        // y = x @ W^T  =>  dX = dY @ W,  dW = dY^T @ x
        let d_in = d_output.matmul(self.layer.weight.data())?;
        let dy_t = d_output.transpose(0, 1)?;
        let d_w = dy_t.matmul(&saved.input)?;
        Ok((d_in, vec![d_w]))
    }
}

#[test]
fn pipeline_1f1b_schedule_bounds_memory_and_matches_unpartitioned_grads() {
    // 1. Balanced layer partitioning
    let parts_80 = partition_layers(80, 4).unwrap();
    assert_eq!(parts_80, vec![0..20, 20..40, 40..60, 60..80]);
    let parts_10 = partition_layers(10, 3).unwrap();
    assert_eq!(parts_10, vec![0..4, 4..7, 7..10]);

    // 2. 1F1B schedule bounds peak in-flight activations to O(num_stages) << num_microbatches
    let num_stages = 4usize;
    let num_mb = 16usize;
    for stage_id in 0..num_stages {
        let sched = build_1f1b_schedule(stage_id, num_stages, num_mb).unwrap();
        assert_eq!(sched.len(), num_mb * 2);
        let peak = peak_inflight_activations(&sched);
        assert_eq!(
            peak,
            num_stages - stage_id,
            "stage {stage_id}: 1F1B peak activations must equal num_stages - stage_id"
        );
    }
    assert!((pipeline_bubble_fraction(4, 16) - 3.0 / 19.0).abs() < 1e-9);

    // 3. 3-stage pipeline forward+backward over 4 microbatches matches unpartitioned Tape grads
    let mut rng = Rng::from_seed(11);
    let l0 = Linear::new("l0", 4, 6, false, DType::F32, &mut rng).unwrap();
    let l1 = Linear::new("l1", 6, 5, false, DType::F32, &mut rng).unwrap();
    let l2 = Linear::new("l2", 5, 3, false, DType::F32, &mut rng).unwrap();

    let mut microbatches = Vec::new();
    for _ in 0..4 {
        let xv: Vec<f32> = (0..8).map(|_| rng.normal(0.0, 0.5) as f32).collect();
        let yv: Vec<f32> = (0..6).map(|_| rng.normal(0.0, 0.5) as f32).collect();
        microbatches.push((
            Tensor::from_f32(&xv, vec![2, 4]).unwrap(),
            Tensor::from_f32(&yv, vec![2, 3]).unwrap(),
        ));
    }

    // Reference unpartitioned gradients averaged across 4 microbatches
    let mut ref_g0 = Tensor::zeros(vec![6, 4], DType::F32).unwrap();
    let mut ref_g1 = Tensor::zeros(vec![5, 6], DType::F32).unwrap();
    let mut ref_g2 = Tensor::zeros(vec![3, 5], DType::F32).unwrap();
    let mut ref_loss_sum = 0.0f64;

    for (x, y) in &microbatches {
        let mut tape = Tape::new();
        let vx = tape.var(x.clone(), false);
        let vy = tape.var(y.clone(), false);
        let (h0, p0) = l0.forward(&mut tape, vx).unwrap();
        let (h1, p1) = l1.forward(&mut tape, h0).unwrap();
        let (out, p2) = l2.forward(&mut tape, h1).unwrap();
        let diff = tape.sub(out, vy).unwrap();
        let sq = tape.mul(diff, diff).unwrap();
        let loss = tape.mean(sq).unwrap();
        ref_loss_sum += f64::from(tape.value(loss).unwrap().to_f32_vec().unwrap()[0]);
        let grads = tape.backward(loss).unwrap();
        ref_g0 = ref_g0.add(grads.get(p0[0]).unwrap()).unwrap();
        ref_g1 = ref_g1.add(grads.get(p1[0]).unwrap()).unwrap();
        ref_g2 = ref_g2.add(grads.get(p2[0]).unwrap()).unwrap();
    }
    let inv = Tensor::full(vec![], 0.25, DType::F32).unwrap();
    let ref_grads = [
        ref_g0.mul(&inv).unwrap().to_f32_vec().unwrap(),
        ref_g1.mul(&inv).unwrap().to_f32_vec().unwrap(),
        ref_g2.mul(&inv).unwrap().to_f32_vec().unwrap(),
    ];

    // 3-stage Pipeline execution
    let stages = [
        LinearStage { layer: l0 },
        LinearStage { layer: l1 },
        LinearStage { layer: l2 },
    ];
    let (pipe_loss, pipe_grads) = run_pipeline_step(&stages, &microbatches, |pred, target| {
        let diff = pred.sub(target)?;
        let sq = diff.mul(&diff)?;
        let loss = f64::from(sq.mean()?.to_f32_vec()?[0]);
        let scale = Tensor::full(vec![], 2.0 / (pred.numel() as f64), DType::F32)?;
        let d_pred = diff.mul(&scale)?;
        Ok((loss, d_pred))
    })
    .unwrap();

    assert!((pipe_loss - ref_loss_sum * 0.25).abs() < 1e-5);
    for s in 0..3 {
        let got = pipe_grads[s][0].to_f32_vec().unwrap();
        for (i, (&a, &b)) in got.iter().zip(ref_grads[s].iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "stage {s} grad[{i}] mismatch: pipe={a}, ref={b}"
            );
        }
    }
}
