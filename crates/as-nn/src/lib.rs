//! Modular neural network framework built on `as-tensor` and `as-autograd`.
//!
//! Provides:
//! - Deterministic PRNG and weight initializers ([`Rng`], [`xavier_uniform`], [`kaiming_normal`])
//! - Trainable [`Param`] and [`Module`] abstractions
//! - Differentiable activations (`sigmoid`, `tanh`, `silu`, `gelu`, `softmax`, `log_softmax`)
//! - Differentiable losses (`mse_loss`, `cross_entropy_loss`)
//! - Core layers: [`Linear`], [`Embedding`], [`LayerNorm`], [`RmsNorm`], [`Dropout`], [`Conv2d`]
//! - Attention & Transformer blocks: [`MultiHeadAttention`], [`TransformerBlock`]

#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

pub mod activations;
pub mod flash_attn;
pub mod init;
pub mod layers;
pub mod lora;
pub mod loss;
pub mod moe;
pub mod module;
pub mod transformer;

pub use activations::{gelu, log_softmax, sigmoid, silu, softmax, tanh};
pub use flash_attn::{
    FlashAttnConfig, FlashAttnOutput, flash_attention_backward, flash_attention_forward,
};
pub use init::{Rng, kaiming_normal, kaiming_normal_on, xavier_uniform, xavier_uniform_on};
pub use layers::{Conv2d, Dropout, Embedding, LayerNorm, Linear, RmsNorm};
pub use lora::LoRALinear;
pub use loss::{cross_entropy_loss, mse_loss};
pub use moe::{ExpertMlp, MoeConfig, MoeLayer, MoeOutput};
pub use module::{Module, Param};
pub use transformer::{MultiHeadAttention, TransformerBlock};
