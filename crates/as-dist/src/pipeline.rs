//! Pipeline Parallelism: balanced layer partitioning, PipeDream-Flush / Megatron-LM
//! **1F1B (One-Forward-One-Backward)** schedule, and multi-stage microbatch execution.
//!
//! Splits deep models (e.g., 80–128 Transformer layers) across `num_stages` devices
//! while keeping peak in-flight activation memory bounded by `O(num_stages)` instead of
//! `O(num_microbatches)`.

use core::ops::Range;

use as_core::{Error, Result};
use as_tensor::Tensor;

/// A single scheduled action for a pipeline stage under the 1F1B schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineAction {
    /// Run forward pass for `microbatch` and send activation to `stage_id + 1`.
    Forward {
        /// Zero-based microbatch index.
        microbatch: usize,
    },
    /// Run backward pass for `microbatch` and send input gradient to `stage_id - 1`.
    Backward {
        /// Zero-based microbatch index.
        microbatch: usize,
    },
}

/// Balanced contiguous partitioning of `total_layers` across `num_stages` pipeline stages.
pub fn partition_layers(total_layers: usize, num_stages: usize) -> Result<Vec<Range<usize>>> {
    if num_stages == 0 {
        return Err(Error::InvalidArgument {
            context: "partition_layers",
            reason: "num_stages must be >= 1".to_owned(),
        });
    }
    let base = total_layers / num_stages;
    let rem = total_layers % num_stages;
    let mut ranges = Vec::with_capacity(num_stages);
    let mut cursor = 0usize;
    for s in 0..num_stages {
        let count = base + usize::from(s < rem);
        ranges.push(cursor..cursor + count);
        cursor += count;
    }
    Ok(ranges)
}

/// Generates the exact **1F1B (One-Forward-One-Backward)** execution schedule for `stage_id`
/// in a `num_stages`-stage pipeline processing `num_microbatches` microbatches.
///
/// Guarantees:
/// - Every microbatch `0..num_microbatches` executes exactly 1 `Forward` followed later by 1 `Backward`.
/// - Maximum simultaneously in-flight (un-freed) activations on `stage_id` is at most
///   `min(num_stages - stage_id, num_microbatches)`.
pub fn build_1f1b_schedule(
    stage_id: usize,
    num_stages: usize,
    num_microbatches: usize,
) -> Result<Vec<PipelineAction>> {
    if num_stages == 0 || stage_id >= num_stages {
        return Err(Error::InvalidArgument {
            context: "build_1f1b_schedule",
            reason: format!("invalid stage_id={stage_id} for num_stages={num_stages}"),
        });
    }
    if num_microbatches == 0 {
        return Ok(Vec::new());
    }

    let warmup_steps = (num_stages - stage_id - 1).min(num_microbatches);
    let steady_steps = num_microbatches - warmup_steps;

    let mut schedule = Vec::with_capacity(num_microbatches * 2);
    let mut next_fwd = 0usize;
    let mut next_bwd = 0usize;

    // 1. Warmup phase: fill pipeline
    for _ in 0..warmup_steps {
        schedule.push(PipelineAction::Forward {
            microbatch: next_fwd,
        });
        next_fwd += 1;
    }

    // 2. Steady-state 1F1B phase: peak activation memory stays constant
    for _ in 0..steady_steps {
        schedule.push(PipelineAction::Forward {
            microbatch: next_fwd,
        });
        next_fwd += 1;
        schedule.push(PipelineAction::Backward {
            microbatch: next_bwd,
        });
        next_bwd += 1;
    }

    // 3. Cooldown phase: drain remaining backward passes
    while next_bwd < num_microbatches {
        schedule.push(PipelineAction::Backward {
            microbatch: next_bwd,
        });
        next_bwd += 1;
    }

    Ok(schedule)
}

/// Computes the peak number of simultaneously live (un-freed) microbatch activations
/// for a given [`PipelineAction`] schedule.
pub fn peak_inflight_activations(schedule: &[PipelineAction]) -> usize {
    let mut live = 0usize;
    let mut peak = 0usize;
    for action in schedule {
        match action {
            PipelineAction::Forward { .. } => {
                live += 1;
                if live > peak {
                    peak = live;
                }
            }
            PipelineAction::Backward { .. } => {
                live = live.saturating_sub(1);
            }
        }
    }
    peak
}

/// Computes the theoretical pipeline bubble fraction `(P - 1) / (M + P - 1)` for
/// `num_stages = P` and `num_microbatches = M`.
pub fn pipeline_bubble_fraction(num_stages: usize, num_microbatches: usize) -> f64 {
    if num_stages <= 1 || num_microbatches == 0 {
        return 0.0;
    }
    let p_minus_1 = (num_stages - 1) as f64;
    p_minus_1 / ((num_microbatches as f64) + p_minus_1)
}

/// Executes a multi-stage sequential forward/backward pipeline over `microbatches`,
/// accumulating parameter gradients across all microbatches and returning the mean loss.
///
/// Each stage implements forward `input -> (output, saved_ctx)` and backward
/// `(saved_ctx, d_output) -> (d_input, stage_param_grads)`.
pub trait PipelineStage {
    /// Saved activation state for one microbatch between forward and backward.
    type Saved;

    /// Forward pass for a single microbatch.
    fn forward_microbatch(&self, input: &Tensor) -> Result<(Tensor, Self::Saved)>;

    /// Backward pass for a single microbatch returning `(d_input, param_grads)`.
    fn backward_microbatch(
        &self,
        saved: Self::Saved,
        d_output: &Tensor,
    ) -> Result<(Tensor, Vec<Tensor>)>;
}

/// Runs a complete `num_stages` pipeline over `microbatches`, accumulating averaged gradients
/// for every stage.
pub fn run_pipeline_step<S, L>(
    stages: &[S],
    microbatches: &[(Tensor, Tensor)],
    loss_and_grad: L,
) -> Result<(f64, Vec<Vec<Tensor>>)>
where
    S: PipelineStage,
    L: Fn(&Tensor, &Tensor) -> Result<(f64, Tensor)>,
{
    if stages.is_empty() || microbatches.is_empty() {
        return Err(Error::InvalidArgument {
            context: "run_pipeline_step",
            reason: "stages and microbatches must be non-empty".to_owned(),
        });
    }

    let num_stages = stages.len();
    let num_mb = microbatches.len();
    let mut total_loss = 0.0f64;
    let mut accum_grads: Vec<Option<Vec<Tensor>>> = (0..num_stages).map(|_| None).collect();

    for (x_mb, y_mb) in microbatches {
        // Forward through all stages 0..num_stages
        let mut act = x_mb.clone();
        let mut saved_stack: Vec<S::Saved> = Vec::with_capacity(num_stages);
        for stage in stages {
            let (out, saved) = stage.forward_microbatch(&act)?;
            saved_stack.push(saved);
            act = out;
        }

        // Compute loss and dL/d(final_output) at last stage
        let (mb_loss, mut d_act) = loss_and_grad(&act, y_mb)?;
        total_loss += mb_loss;

        // Backward through stages in reverse order
        for stage_idx in (0..num_stages).rev() {
            let saved = saved_stack.pop().ok_or(Error::InternalInvariant {
                message: "run_pipeline_step missing saved activation",
            })?;
            let stage = stages.get(stage_idx).ok_or(Error::InternalInvariant {
                message: "run_pipeline_step stage index out of bounds",
            })?;
            let (d_in, p_grads) = stage.backward_microbatch(saved, &d_act)?;
            d_act = d_in;

            if let Some(slot) = accum_grads.get_mut(stage_idx) {
                match slot {
                    None => *slot = Some(p_grads),
                    Some(acc) => {
                        for (a, g) in acc.iter_mut().zip(p_grads.iter()) {
                            *a = a.add(g)?;
                        }
                    }
                }
            }
        }
    }

    // Average accumulated gradients by num_microbatches
    let inv_mb = 1.0 / (num_mb as f64);
    let mut final_grads = Vec::with_capacity(num_stages);
    for slot in accum_grads {
        let grads = slot.ok_or(Error::InternalInvariant {
            message: "run_pipeline_step missing accumulated grads",
        })?;
        let mut avg = Vec::with_capacity(grads.len());
        for g in grads {
            let scale = Tensor::full(vec![], inv_mb, g.dtype())?;
            avg.push(g.mul(&scale)?);
        }
        final_grads.push(avg);
    }

    Ok((total_loss * inv_mb, final_grads))
}
