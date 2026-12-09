//! Sparse Mixture-of-Experts (MoE) layer with Top-K routing and Switch-Transformer
//! load-balancing auxiliary loss, generic over any [`Backend`].

use as_autograd::{Tape, VarId};
use as_core::{DType, Error, Result};
use as_tensor::{Backend, CpuBackend, Tensor};

use crate::activations::{gelu, softmax};
use crate::init::Rng;
use crate::layers::Linear;
use crate::module::{Module, Param};

/// Configuration for a [`MoeLayer`].
#[derive(Debug, Clone, Copy)]
pub struct MoeConfig {
    /// Model embedding dimension (`d_model`).
    pub embed_dim: usize,
    /// Hidden dimension inside each expert feed-forward network.
    pub hidden_dim: usize,
    /// Total number of experts `E`.
    pub num_experts: usize,
    /// Number of active experts routed per token (`1 <= top_k <= num_experts`).
    pub top_k: usize,
    /// Weight coefficient for the load-balancing auxiliary loss (typical: `0.01`).
    pub aux_loss_coef: f64,
}

/// A single feed-forward expert MLP (`Linear -> GELU -> Linear`) on any [`Backend`].
#[derive(Debug, Clone)]
pub struct ExpertMlp<B: Backend = CpuBackend> {
    /// Up-projection `[hidden_dim, embed_dim]`.
    pub up: Linear<B>,
    /// Down-projection `[embed_dim, hidden_dim]`.
    pub down: Linear<B>,
}

impl<B: Backend> ExpertMlp<B> {
    /// Creates a new [`ExpertMlp`] on any [`Backend`].
    pub fn new_on(
        prefix: &str,
        embed_dim: usize,
        hidden_dim: usize,
        dtype: DType,
        rng: &mut Rng,
        backend: B,
    ) -> Result<Self> {
        Ok(Self {
            up: Linear::new_on(
                &format!("{prefix}.up"),
                embed_dim,
                hidden_dim,
                true,
                dtype,
                rng,
                backend.clone(),
            )?,
            down: Linear::new_on(
                &format!("{prefix}.down"),
                hidden_dim,
                embed_dim,
                true,
                dtype,
                rng,
                backend,
            )?,
        })
    }

    /// Forward pass through this expert.
    pub fn forward(&self, tape: &mut Tape<B>, x: VarId) -> Result<(VarId, Vec<VarId>)> {
        let (h, mut p) = self.up.forward(tape, x)?;
        let act = gelu(tape, h)?;
        let (out, p2) = self.down.forward(tape, act)?;
        p.extend(p2);
        Ok((out, p))
    }
}

impl<B: Backend> Module<B> for ExpertMlp<B> {
    fn parameters(&self) -> Vec<&Param<B>> {
        let mut p = self.up.parameters();
        p.extend(self.down.parameters());
        p
    }

    fn parameters_mut(&mut self) -> Vec<&mut Param<B>> {
        let mut p = self.up.parameters_mut();
        p.extend(self.down.parameters_mut());
        p
    }
}

/// Output of [`MoeLayer::forward`].
#[derive(Debug, Clone)]
pub struct MoeOutput {
    /// Combined sparse-routed output [`VarId`] matching input shape.
    pub out: VarId,
    /// Scalar Switch-Transformer load-balancing auxiliary loss (already scaled by `aux_loss_coef`).
    pub aux_loss: VarId,
    /// Parameter [`VarId`]s registered on the tape in deterministic `Module::parameters()` order.
    pub param_vars: Vec<VarId>,
    /// Number of token dispatches received by each expert (for monitoring routing balance).
    pub expert_counts: Vec<usize>,
}

/// Sparse Mixture-of-Experts layer (`Top-K` gated routing + load-balancing loss) on any [`Backend`].
#[derive(Debug, Clone)]
pub struct MoeLayer<B: Backend = CpuBackend> {
    /// Linear gating router `[num_experts, embed_dim]`.
    pub router: Linear<B>,
    /// Expert MLPs (`len == cfg.num_experts`).
    pub experts: Vec<ExpertMlp<B>>,
    cfg: MoeConfig,
}

impl MoeLayer<CpuBackend> {
    /// Creates a new [`MoeLayer`] on `CpuBackend`.
    pub fn new(prefix: &str, cfg: MoeConfig, dtype: DType, rng: &mut Rng) -> Result<Self> {
        Self::new_on(prefix, cfg, dtype, rng, CpuBackend::new())
    }
}

impl<B: Backend> MoeLayer<B> {
    /// Creates a new [`MoeLayer`] on any [`Backend`].
    pub fn new_on(
        prefix: &str,
        cfg: MoeConfig,
        dtype: DType,
        rng: &mut Rng,
        backend: B,
    ) -> Result<Self> {
        if cfg.num_experts == 0 || cfg.top_k == 0 || cfg.top_k > cfg.num_experts {
            return Err(Error::InvalidArgument {
                context: "MoeLayer::new_on",
                reason: format!(
                    "invalid MoE routing config: num_experts={}, top_k={}",
                    cfg.num_experts, cfg.top_k
                ),
            });
        }
        let router = Linear::new_on(
            &format!("{prefix}.router"),
            cfg.embed_dim,
            cfg.num_experts,
            false,
            dtype,
            rng,
            backend.clone(),
        )?;
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for e in 0..cfg.num_experts {
            experts.push(ExpertMlp::new_on(
                &format!("{prefix}.expert_{e}"),
                cfg.embed_dim,
                cfg.hidden_dim,
                dtype,
                rng,
                backend.clone(),
            )?);
        }
        Ok(Self {
            router,
            experts,
            cfg,
        })
    }

    /// Returns the MoE configuration.
    pub const fn config(&self) -> MoeConfig {
        self.cfg
    }

    /// Forward pass supporting `[N, D]` or `[B, T, D]` inputs.
    ///
    /// Routes each token to its `top_k` highest-scoring experts, renormalizes their gate
    /// weights, and returns the combined output plus the Switch load-balancing auxiliary loss.
    pub fn forward(&self, tape: &mut Tape<B>, x: VarId) -> Result<MoeOutput> {
        let x_val = tape.value(x)?;
        let orig_dims = x_val.dims().to_vec();
        let rank = x_val.rank();
        if rank != 2 && rank != 3 {
            return Err(Error::InvalidRank {
                context: "MoeLayer::forward",
                rank,
                expected: 3,
            });
        }
        let d = x_val.shape().dim(rank - 1)?;
        if d != self.cfg.embed_dim {
            return Err(Error::ShapeMismatch {
                context: "MoeLayer::forward embed_dim",
                expected: vec![self.cfg.embed_dim],
                actual: vec![d],
            });
        }
        let num_tokens = x_val.numel() / d;
        let dtype = x_val.dtype();
        let backend = x_val.backend().clone();
        let num_e = self.cfg.num_experts;

        let x_2d = if rank == 3 {
            tape.reshape(x, vec![num_tokens, d])?
        } else {
            x
        };

        // 1. Router logits [N, E] -> softmax probabilities [N, E]
        let (router_logits, mut param_vars) = self.router.forward(tape, x_2d)?;
        let router_probs = softmax(tape, router_logits, 1)?;

        // 2. Top-K sparse mask [N, E] & expert dispatch counts (evaluated on host for discrete top-k)
        let probs_f32 = {
            let p_val = tape.value(router_probs)?;
            if p_val.dtype() == DType::F32 {
                p_val.to_f32_vec()?
            } else {
                p_val.to_dtype(DType::F32)?.to_f32_vec()?
            }
        };

        let mut expert_counts = vec![0usize; num_e];
        let mut mask_vals = vec![0.0f32; num_tokens * num_e];

        for tok in 0..num_tokens {
            let row_off = tok * num_e;
            let mut ranked: Vec<(usize, f32)> = (0..num_e)
                .map(|e| (e, probs_f32.get(row_off + e).copied().unwrap_or(0.0)))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

            let mut top_sum = 0.0f32;
            for &(e_idx, p_val) in ranked.iter().take(self.cfg.top_k) {
                top_sum += p_val;
                if let Some(c) = expert_counts.get_mut(e_idx) {
                    *c += 1;
                }
            }
            let norm = if top_sum > 1e-12 { 1.0 / top_sum } else { 1.0 };
            for &(e_idx, _) in ranked.iter().take(self.cfg.top_k) {
                if let Some(slot) = mask_vals.get_mut(row_off + e_idx) {
                    *slot = norm;
                }
            }
        }

        // Masked & renormalized top-k gate weights [N, E] (differentiable through router_probs!)
        let mask_t = from_f32_as(&mask_vals, vec![num_tokens, num_e], dtype, backend.clone())?;
        let mask_var = tape.var(mask_t, false);
        let sparse_gates = tape.mul(router_probs, mask_var)?;

        // 3. Switch-Transformer load-balancing auxiliary loss:
        //    aux = aux_loss_coef * E * sum_e(f_e * mean_tok(P_e))
        let total_dispatches = (num_tokens * self.cfg.top_k).max(1) as f32;
        let f_vec: Vec<f32> = expert_counts
            .iter()
            .map(|&c| (c as f32) / total_dispatches)
            .collect();
        let f_t = from_f32_as(&f_vec, vec![1, num_e], dtype, backend.clone())?;
        let f_var = tape.var(f_t, false);
        let mean_p = tape.mean_axis(router_probs, 0, true)?; // [1, E]
        let prod_fp = tape.mul(f_var, mean_p)?;
        let sum_fp = tape.sum(prod_fp)?;
        let aux_scale = tape.var(
            Tensor::full_on(
                vec![],
                self.cfg.aux_loss_coef * (num_e as f64),
                dtype,
                backend.clone(),
            )?,
            false,
        );
        let aux_loss = tape.mul(sum_fp, aux_scale)?;

        // 4. Sparse expert dispatch & gated accumulation (all experts register params deterministically)
        let mut combined: Option<VarId> = None;
        for (e_idx, expert) in self.experts.iter().enumerate() {
            let (e_out, e_params) = expert.forward(tape, x_2d)?;
            param_vars.extend(e_params);

            // Extract column e_idx of sparse_gates as [N, 1] via one-hot selector [E, 1]
            let mut col_sel = vec![0.0f32; num_e];
            if let Some(s) = col_sel.get_mut(e_idx) {
                *s = 1.0;
            }
            let sel_t = from_f32_as(&col_sel, vec![num_e, 1], dtype, backend.clone())?;
            let sel_var = tape.var(sel_t, false);
            let gate_col = tape.matmul(sparse_gates, sel_var)?; // [N, 1]
            let weighted = tape.mul(e_out, gate_col)?; // [N, D] broadcast

            combined = Some(match combined {
                None => weighted,
                Some(acc) => tape.add(acc, weighted)?,
            });
        }

        let out_2d = combined.ok_or(Error::InternalInvariant {
            message: "MoeLayer has no experts",
        })?;
        let out = if rank == 3 {
            tape.reshape(out_2d, orig_dims)?
        } else {
            out_2d
        };

        Ok(MoeOutput {
            out,
            aux_loss,
            param_vars,
            expert_counts,
        })
    }
}

impl<B: Backend> Module<B> for MoeLayer<B> {
    fn parameters(&self) -> Vec<&Param<B>> {
        let mut p = self.router.parameters();
        for e in &self.experts {
            p.extend(e.parameters());
        }
        p
    }

    fn parameters_mut(&mut self) -> Vec<&mut Param<B>> {
        let mut p = self.router.parameters_mut();
        for e in &mut self.experts {
            p.extend(e.parameters_mut());
        }
        p
    }
}

fn from_f32_as<B: Backend>(
    vals: &[f32],
    shape: Vec<usize>,
    dtype: DType,
    backend: B,
) -> Result<Tensor<B>> {
    let t = Tensor::from_f32_on(vals, shape, backend)?;
    if dtype == DType::F32 {
        Ok(t)
    } else {
        t.to_dtype(dtype)
    }
}
