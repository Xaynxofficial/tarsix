//! Trainable parameter wrapper and [`Module`] trait contract.

use as_autograd::{Tape, VarId};
use as_core::{DType, Shape};
use as_tensor::{Backend, CpuBackend, Tensor};

/// A named trainable model parameter on any [`Backend`].
#[derive(Debug, Clone)]
pub struct Param<B: Backend = CpuBackend> {
    name: String,
    data: Tensor<B>,
}

impl<B: Backend> Param<B> {
    /// Creates a new trainable [`Param`].
    pub fn new(name: impl Into<String>, data: Tensor<B>) -> Self {
        Self {
            name: name.into(),
            data,
        }
    }

    /// Returns the parameter's hierarchical name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Borrows the underlying [`Tensor`].
    pub fn data(&self) -> &Tensor<B> {
        &self.data
    }

    /// Returns the backend hosting this parameter's storage.
    pub fn backend(&self) -> &B {
        self.data.backend()
    }

    /// Returns the parameter's [`Shape`].
    pub fn shape(&self) -> &Shape {
        self.data.shape()
    }

    /// Returns the parameter's [`DType`].
    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    /// Replaces the parameter's data tensor (used by optimizers and checkpoint loading).
    pub fn set_data(&mut self, new_data: Tensor<B>) {
        self.data = new_data;
    }

    /// Registers this parameter on `tape` with `requires_grad = true`.
    pub fn register(&self, tape: &mut Tape<B>) -> VarId {
        tape.var(self.data.clone(), true)
    }
}

/// Trait implemented by all neural network layers and composite models.
pub trait Module<B: Backend = CpuBackend> {
    /// Returns immutable references to all trainable parameters in deterministic order.
    fn parameters(&self) -> Vec<&Param<B>>;

    /// Returns mutable references to all trainable parameters in deterministic order.
    fn parameters_mut(&mut self) -> Vec<&mut Param<B>>;

    /// Total number of scalar trainable parameters.
    fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.data().numel()).sum()
    }
}
