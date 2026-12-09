//! Automatic Mixed Precision (AMP) training primitives:
//! - [`GradScaler`]: dynamic loss scaling with automatic NaN/Inf overflow detection & backoff.
//! - [`MixedPrecisionOptimizer`]: maintains FP32 master weights while running forward/backward
//!   in low precision (`BF16` or `F16`), halving activation & weight memory traffic.

use std::collections::HashMap;
use std::marker::PhantomData;

use as_autograd::{Tape, VarId};
use as_core::{DType, Error, Result};
use as_nn::Param;
use as_tensor::{Backend, CpuBackend, Tensor};

use crate::optimizers::Optimizer;

/// Dynamic loss scaler for `F16` / `BF16` mixed-precision training.
///
/// Scales loss before backward to keep small gradients representable in half precision,
/// unscales gradients before optimizer updates, and automatically backs off on `NaN`/`Inf`.
#[derive(Debug, Clone)]
pub struct GradScaler {
    scale: f64,
    growth_factor: f64,
    backoff_factor: f64,
    growth_interval: u64,
    min_scale: f64,
    max_scale: f64,
    clean_steps: u64,
    skipped_steps: u64,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self::new(65_536.0)
    }
}

impl GradScaler {
    /// Creates a new [`GradScaler`] with standard AMP defaults (`growth=2.0`, `backoff=0.5`, `interval=2000`).
    pub fn new(init_scale: f64) -> Self {
        Self {
            scale: init_scale.max(1.0),
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            min_scale: 1.0,
            max_scale: 16_777_216.0,
            clean_steps: 0,
            skipped_steps: 0,
        }
    }

    /// Creates a [`GradScaler`] with custom growth/backoff hyperparameters.
    pub fn with_config(
        init_scale: f64,
        growth_factor: f64,
        backoff_factor: f64,
        growth_interval: u64,
    ) -> Result<Self> {
        if !init_scale.is_finite() || init_scale < 1.0 {
            return Err(Error::InvalidArgument {
                context: "GradScaler::with_config",
                reason: "init_scale must be finite and >= 1.0".to_owned(),
            });
        }
        if !growth_factor.is_finite() || growth_factor <= 1.0 {
            return Err(Error::InvalidArgument {
                context: "GradScaler::with_config",
                reason: "growth_factor must be > 1.0".to_owned(),
            });
        }
        if !backoff_factor.is_finite() || !(0.0..1.0).contains(&backoff_factor) {
            return Err(Error::InvalidArgument {
                context: "GradScaler::with_config",
                reason: "backoff_factor must be in (0.0, 1.0)".to_owned(),
            });
        }
        Ok(Self {
            scale: init_scale,
            growth_factor,
            backoff_factor,
            growth_interval: growth_interval.max(1),
            min_scale: 1.0,
            max_scale: 16_777_216.0,
            clean_steps: 0,
            skipped_steps: 0,
        })
    }

    /// Returns the current loss scale factor.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Returns the total number of optimizer steps skipped due to gradient overflow.
    pub fn skipped_steps(&self) -> u64 {
        self.skipped_steps
    }

    /// Multiplies `loss` on `tape` by the current scale factor prior to `tape.backward`.
    pub fn scale_loss<B: Backend>(&self, tape: &mut Tape<B>, loss: VarId) -> Result<VarId> {
        let val = tape.value(loss)?;
        let scale_t = Tensor::full_on(vec![], self.scale, val.dtype(), val.backend().clone())?;
        let scale_var = tape.var(scale_t, false);
        tape.mul(loss, scale_var)
    }

    /// Unscales `grads` into `F32` (dividing by `self.scale`) and checks every element for `NaN`/`Inf`.
    ///
    /// Returns `Ok(Some(fp32_grads))` when all gradients are finite, or `Ok(None)` if overflow occurred.
    pub fn unscale_to_f32<B: Backend>(
        &self,
        grads: &[Option<&Tensor<B>>],
    ) -> Result<Option<Vec<Option<Tensor<B>>>>> {
        let inv_scale = 1.0 / self.scale;
        let mut out = Vec::with_capacity(grads.len());
        for grad_opt in grads {
            let Some(g) = grad_opt else {
                out.push(None);
                continue;
            };
            let g_f32 = if g.dtype() == DType::F32 {
                (*g).clone()
            } else {
                g.to_dtype(DType::F32)?
            };
            let inv_t = Tensor::full_on(vec![], inv_scale, DType::F32, g.backend().clone())?;
            let unscaled = g_f32.mul(&inv_t)?;
            let vals = unscaled.to_f32_vec()?;
            if vals.iter().any(|v| !v.is_finite()) {
                return Ok(None);
            }
            out.push(Some(unscaled));
        }
        Ok(Some(out))
    }

    /// Updates the dynamic scale after a training step.
    pub fn update(&mut self, found_inf: bool) {
        if found_inf {
            self.scale = (self.scale * self.backoff_factor).max(self.min_scale);
            self.clean_steps = 0;
            self.skipped_steps += 1;
        } else {
            self.clean_steps += 1;
            if self.clean_steps >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).min(self.max_scale);
                self.clean_steps = 0;
            }
        }
    }
}

/// Mixed-precision optimizer wrapper maintaining FP32 master weights while updating
/// low-precision (`BF16` or `F16`) model parameters cleanly on any [`Backend`].
#[derive(Debug, Clone)]
pub struct MixedPrecisionOptimizer<O, B: Backend = CpuBackend> {
    inner: O,
    scaler: GradScaler,
    master_params: HashMap<String, Param<B>>,
    _backend: PhantomData<B>,
}

impl<O: Optimizer<B>, B: Backend> MixedPrecisionOptimizer<O, B> {
    /// Wraps an inner optimizer (`AdamW`, `Adam`, `Sgd`) with dynamic loss scaling and FP32 master weights.
    pub fn new(inner: O, scaler: GradScaler) -> Self {
        Self {
            inner,
            scaler,
            master_params: HashMap::new(),
            _backend: PhantomData,
        }
    }

    /// Returns a reference to the internal [`GradScaler`].
    pub fn scaler(&self) -> &GradScaler {
        &self.scaler
    }

    /// Returns a reference to the inner FP32 optimizer.
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns a mutable reference to the inner FP32 optimizer.
    pub fn inner_mut(&mut self) -> &mut O {
        &mut self.inner
    }

    /// Scales `loss` before `tape.backward`.
    pub fn scale_loss(&self, tape: &mut Tape<B>, loss: VarId) -> Result<VarId> {
        self.scaler.scale_loss(tape, loss)
    }

    /// Unscales low-precision gradients, checks for overflow, updates FP32 master weights,
    /// and casts updated master weights back to each parameter's compute dtype (`BF16` / `F16` / `F32`).
    ///
    /// Returns `Ok(true)` if the step was applied, or `Ok(false)` if skipped due to `NaN`/`Inf`.
    pub fn step(
        &mut self,
        params: &mut [&mut Param<B>],
        grads: &[Option<&Tensor<B>>],
    ) -> Result<bool> {
        if params.len() != grads.len() {
            return Err(Error::BufferLengthMismatch {
                expected: params.len(),
                actual: grads.len(),
            });
        }

        let Some(fp32_grads) = self.scaler.unscale_to_f32(grads)? else {
            self.scaler.update(true);
            return Ok(false);
        };

        // Ensure every parameter has an FP32 master copy
        for p in params.iter() {
            if !self.master_params.contains_key(p.name()) {
                let master_t = if p.dtype() == DType::F32 {
                    p.data().clone()
                } else {
                    p.data().to_dtype(DType::F32)?
                };
                self.master_params
                    .insert(p.name().to_owned(), Param::new(p.name(), master_t));
            }
        }

        // Update all FP32 master parameters in a single inner.step() call so Adam/AdamW step_count increments once
        let mut owned_masters: Vec<Param<B>> = Vec::with_capacity(params.len());
        for p in params.iter() {
            let master = self
                .master_params
                .remove(p.name())
                .ok_or(Error::InternalInvariant {
                    message: "MixedPrecisionOptimizer missing master param",
                })?;
            owned_masters.push(master);
        }
        {
            let mut m_refs: Vec<&mut Param<B>> = owned_masters.iter_mut().collect();
            let g_refs: Vec<Option<&Tensor<B>>> = fp32_grads.iter().map(Option::as_ref).collect();
            self.inner.step(&mut m_refs, &g_refs)?;
        }
        for (p, master) in params.iter_mut().zip(owned_masters.into_iter()) {
            let target_dtype = p.dtype();
            let updated = if target_dtype == DType::F32 {
                master.data().clone()
            } else {
                master.data().to_dtype(target_dtype)?
            };
            p.set_data(updated);
            self.master_params.insert(p.name().to_owned(), master);
        }

        self.scaler.update(false);
        Ok(true)
    }

    /// Returns the current learning rate.
    pub fn learning_rate(&self) -> f64 {
        self.inner.learning_rate()
    }

    /// Updates the learning rate on the inner optimizer.
    pub fn set_learning_rate(&mut self, lr: f64) {
        self.inner.set_learning_rate(lr);
    }
}
