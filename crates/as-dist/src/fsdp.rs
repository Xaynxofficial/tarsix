//! ZeRO (Stages 1/2/3) & Fully Sharded Data Parallel (FSDP) distributed training.
//!
//! Partitions optimizer states, gradients, and (in [`ShardingStrategy::FullShard`])
//! model parameters across `world_size` workers so each rank holds only
//! `1 / world_size` of persistent training state — enabling 7B–100B+ parameter training
//! without replicating full AdamW momentum/variance buffers on every device.

use std::collections::HashMap;

use as_core::{DType, Error, Result};
use as_nn::Param;
use as_optim::Optimizer;
use as_tensor::Tensor;

use crate::comm::{AllReduceOp, Communicator};

/// Memory sharding level across data-parallel ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardingStrategy {
    /// ZeRO Stage 1: Partition optimizer states (`m`, `v`) across ranks (`~4x` AdamW memory savings).
    ZeroStage1,
    /// ZeRO Stage 2: Partition optimizer states + gradients across ranks.
    ZeroStage2,
    /// ZeRO Stage 3 / FSDP: Partition parameters, gradients, and optimizer states across ranks
    /// (`world_size`x persistent memory reduction; full params are all-gathered on demand).
    FullShard,
}

/// Metadata describing how a parameter tensor is partitioned across `world_size` ranks.
#[derive(Debug, Clone)]
pub struct ShardSpec {
    /// Parameter name.
    pub name: String,
    /// Original unsharded tensor dimensions.
    pub orig_dims: Vec<usize>,
    /// Original unsharded element count.
    pub orig_numel: usize,
    /// Original parameter dtype.
    pub dtype: DType,
    /// Equal padded shard length held by each rank.
    pub shard_len: usize,
}

/// ZeRO / FSDP sharded optimizer wrapper around any [`Optimizer`] (`AdamW`, `Adam`, `Sgd`).
///
/// Each rank maintains optimizer state ONLY for its local `1 / world_size` shard of every
/// parameter, runs the inner optimizer on its local shard, and all-gathers updated shards
/// so every rank stays mathematically synchronized with single-device training.
pub struct ZeroOptimizer<'a, O: Optimizer, C: Communicator> {
    inner: O,
    comm: &'a C,
    strategy: ShardingStrategy,
    local_shards: HashMap<String, Param>,
    specs: HashMap<String, ShardSpec>,
}

impl<'a, O: Optimizer, C: Communicator> ZeroOptimizer<'a, O, C> {
    /// Creates a new [`ZeroOptimizer`] wrapping `inner` over communicator `comm`.
    pub fn new(inner: O, comm: &'a C, strategy: ShardingStrategy) -> Self {
        Self {
            inner,
            comm,
            strategy,
            local_shards: HashMap::new(),
            specs: HashMap::new(),
        }
    }

    /// Returns the active [`ShardingStrategy`].
    pub const fn strategy(&self) -> ShardingStrategy {
        self.strategy
    }

    /// Returns the total number of scalar elements stored in this rank's local parameter shards.
    pub fn local_shard_numel(&self) -> usize {
        self.local_shards.values().map(|p| p.data().numel()).sum()
    }

    /// Returns the total unsharded parameter count registered with this optimizer.
    pub fn total_unsharded_numel(&self) -> usize {
        self.specs.values().map(|s| s.orig_numel).sum()
    }

    /// Returns the persistent memory compression ratio (`total_unsharded / local_shard`).
    pub fn sharding_factor(&self) -> f64 {
        let local = self.local_shard_numel();
        if local == 0 {
            1.0
        } else {
            (self.total_unsharded_numel() as f64) / (local as f64)
        }
    }

    /// Returns the current learning rate of the inner optimizer.
    pub fn learning_rate(&self) -> f64 {
        self.inner.learning_rate()
    }

    /// Updates the learning rate on the inner optimizer.
    pub fn set_learning_rate(&mut self, lr: f64) {
        self.inner.set_learning_rate(lr);
    }

    /// Broadcasts initial full parameters from rank 0 and initializes this rank's local shards.
    pub fn sync_and_shard_parameters(&mut self, params: &mut [&mut Param]) -> Result<()> {
        let rank = self.comm.rank();
        let world = self.comm.world_size().max(1);

        for param in params.iter_mut() {
            let synced = self.comm.broadcast(param.data(), 0)?;
            param.set_data(synced);

            let (shard_tensor, spec) = slice_local_shard(param.name(), param.data(), rank, world)?;
            self.local_shards.insert(
                param.name().to_owned(),
                Param::new(param.name(), shard_tensor),
            );
            self.specs.insert(param.name().to_owned(), spec);
        }
        Ok(())
    }

    /// Reconstructs full parameters from the persistently sharded FSDP state via `all_gather`.
    ///
    /// Used in [`ShardingStrategy::FullShard`] (ZeRO-3) before forward/backward passes when
    /// full parameters were freed between steps.
    pub fn all_gather_parameters(&self, names: &[&str]) -> Result<Vec<Tensor>> {
        let mut out = Vec::with_capacity(names.len());
        for &name in names {
            let shard = self.local_shards.get(name).ok_or_else(|| Error::InvalidArgument {
                context: "ZeroOptimizer::all_gather_parameters",
                reason: format!("unknown sharded parameter `{name}`"),
            })?;
            let spec = self.specs.get(name).ok_or_else(|| Error::InvalidArgument {
                context: "ZeroOptimizer::all_gather_parameters",
                reason: format!("missing shard spec for `{name}`"),
            })?;
            let gathered = self.comm.all_gather(shard.data())?;
            let full = reconstruct_from_shards(&gathered, spec)?;
            out.push(full);
        }
        Ok(out)
    }

    /// Performs one ZeRO / FSDP optimization step:
    /// 1. Synchronizes (averages) gradients across all ranks.
    /// 2. Extracts ONLY this rank's local `1 / world_size` shard of each gradient.
    /// 3. Updates ONLY this rank's local parameter shard via `self.inner`.
    /// 4. All-gathers updated shards to update `params` in place (or skips materialization if `materialize == false`).
    pub fn step_sharded(
        &mut self,
        params: &mut [&mut Param],
        grads: &[Option<&Tensor>],
        materialize_full: bool,
    ) -> Result<()> {
        if params.len() != grads.len() {
            return Err(Error::BufferLengthMismatch {
                expected: params.len(),
                actual: grads.len(),
            });
        }
        let rank = self.comm.rank();
        let world = self.comm.world_size().max(1);

        // 1. Reduce gradients and extract ONLY this rank's 1/world_size shard for each parameter
        let mut active_names: Vec<String> = Vec::with_capacity(params.len());
        let mut grad_shards: Vec<Option<Tensor>> = Vec::with_capacity(params.len());

        for (param, grad_opt) in params.iter().zip(grads.iter()) {
            if !self.local_shards.contains_key(param.name()) {
                let (shard_tensor, spec) =
                    slice_local_shard(param.name(), param.data(), rank, world)?;
                self.local_shards.insert(
                    param.name().to_owned(),
                    Param::new(param.name(), shard_tensor),
                );
                self.specs.insert(param.name().to_owned(), spec);
            }
            active_names.push(param.name().to_owned());

            if let Some(grad) = grad_opt {
                let avg_grad = self.comm.all_reduce(grad, AllReduceOp::Mean)?;
                let (grad_shard, _) = slice_local_shard(param.name(), &avg_grad, rank, world)?;
                drop(avg_grad);
                grad_shards.push(Some(grad_shard));
            } else {
                grad_shards.push(None);
            }
        }

        // 2. Run inner optimizer ONCE across all local shards so step_count & bias correction match exactly
        let mut owned_shards: Vec<Param> = Vec::with_capacity(active_names.len());
        for name in &active_names {
            let p = self
                .local_shards
                .remove(name)
                .ok_or(Error::InternalInvariant {
                    message: "ZeroOptimizer missing local shard",
                })?;
            owned_shards.push(p);
        }
        {
            let mut p_refs: Vec<&mut Param> = owned_shards.iter_mut().collect();
            let g_refs: Vec<Option<&Tensor>> = grad_shards.iter().map(Option::as_ref).collect();
            self.inner.step(&mut p_refs, &g_refs)?;
        }

        // 3. Store updated local shards back and optionally all-gather full parameters
        for (param, updated_local) in params.iter_mut().zip(owned_shards.into_iter()) {
            let updated_shard = updated_local.data().clone();
            self.local_shards
                .insert(param.name().to_owned(), updated_local);

            if materialize_full {
                let spec = self.specs.get(param.name()).ok_or(Error::InternalInvariant {
                    message: "ZeroOptimizer missing shard spec",
                })?;
                let gathered = self.comm.all_gather(&updated_shard)?;
                let full = reconstruct_from_shards(&gathered, spec)?;
                param.set_data(full);
            }
        }
        Ok(())
    }

    /// Standard ZeRO step that updates sharded optimizer states and materializes updated full parameters.
    pub fn step(&mut self, params: &mut [&mut Param], grads: &[Option<&Tensor>]) -> Result<()> {
        self.step_sharded(params, grads, true)
    }
}

fn slice_local_shard(
    name: &str,
    tensor: &Tensor,
    rank: usize,
    world_size: usize,
) -> Result<(Tensor, ShardSpec)> {
    let orig_dims = tensor.dims().to_vec();
    let orig_numel = tensor.numel();
    let dtype = tensor.dtype();
    let shard_len = orig_numel.div_ceil(world_size).max(1);
    let padded_len = shard_len * world_size;

    let mut flat = tensor.to_dtype(DType::F64)?.to_f64_vec()?;
    flat.resize(padded_len, 0.0);

    let start = rank * shard_len;
    let end = start + shard_len;
    let shard_slice = flat.get(start..end).ok_or(Error::InternalInvariant {
        message: "slice_local_shard out of bounds",
    })?;

    let shard_f64 = Tensor::from_f64(shard_slice, vec![shard_len])?;
    let shard_t = if dtype == DType::F64 {
        shard_f64
    } else {
        shard_f64.to_dtype(dtype)?
    };

    Ok((
        shard_t,
        ShardSpec {
            name: name.to_owned(),
            orig_dims,
            orig_numel,
            dtype,
            shard_len,
        },
    ))
}

fn reconstruct_from_shards(shards: &[Tensor], spec: &ShardSpec) -> Result<Tensor> {
    let mut flat = Vec::with_capacity(shards.len() * spec.shard_len);
    for shard in shards {
        let vals = shard.to_dtype(DType::F64)?.to_f64_vec()?;
        flat.extend_from_slice(&vals);
    }
    flat.truncate(spec.orig_numel);
    let full_f64 = Tensor::from_f64(&flat, spec.orig_dims.clone())?;
    if spec.dtype == DType::F64 {
        Ok(full_f64)
    } else {
        full_f64.to_dtype(spec.dtype)
    }
}
