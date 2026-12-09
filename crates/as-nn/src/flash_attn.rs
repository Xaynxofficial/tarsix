//! Memory-efficient tiled FlashAttention-2 (Online Softmax) forward and recomputing backward.
//!
//! Computes exact scaled dot-product attention:
//! `O = softmax(Q @ K^T / sqrt(d) + mask) @ V`
//! in tiles of `(block_q, block_kv)` with `O(B * H * T * d)` memory instead of
//! materializing the `O(B * H * T^2)` attention score matrix.

use as_core::{DType, Error, Result};
use as_tensor::{Backend, Tensor};

/// Configuration for tiled FlashAttention execution.
#[derive(Debug, Clone, Copy)]
pub struct FlashAttnConfig {
    /// Query tile size `B_r` (default `32`).
    pub block_q: usize,
    /// Key/Value tile size `B_c` (default `32`).
    pub block_kv: usize,
    /// Apply lower-triangular causal attention mask (`k_pos <= q_pos`).
    pub causal: bool,
}

impl Default for FlashAttnConfig {
    fn default() -> Self {
        Self {
            block_q: 32,
            block_kv: 32,
            causal: true,
        }
    }
}

/// Output of [`flash_attention_forward`], storing only `O` and per-row log-sum-exp `L`
/// (`O(B * H * T)`) for recomputing backward without storing the `T x T` attention matrix.
#[derive(Debug, Clone)]
pub struct FlashAttnOutput<B: Backend> {
    /// Attention output tensor of shape `[B, H, T_q, D]`.
    pub out: Tensor<B>,
    /// Row-wise log-sum-exp statistics of shape `[B, H, T_q]` in `f32`.
    pub logsumexp: Vec<f32>,
}

/// Tiled Online-Softmax FlashAttention forward pass.
///
/// Inputs `q`, `k`, `v` have shape `[batch, heads, seq_q/seq_kv, head_dim]`.
/// Supports `F32`, `F16`, and `BF16` inputs (accumulating internally in `f32` for numerical stability).
pub fn flash_attention_forward<B: Backend>(
    q: &Tensor<B>,
    k: &Tensor<B>,
    v: &Tensor<B>,
    cfg: FlashAttnConfig,
) -> Result<FlashAttnOutput<B>> {
    validate_qkv_shapes(q, k, v)?;
    let block_q = cfg.block_q.max(1);
    let block_kv = cfg.block_kv.max(1);

    let batch = q.shape().dim(0)?;
    let heads = q.shape().dim(1)?;
    let seq_q = q.shape().dim(2)?;
    let head_dim = q.shape().dim(3)?;
    let seq_kv = k.shape().dim(2)?;
    let dtype = q.dtype();
    let backend = q.backend().clone();

    let q_f32 = to_f32_flat(q)?;
    let k_f32 = to_f32_flat(k)?;
    let v_f32 = to_f32_flat(v)?;

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out_f32 = vec![0.0f32; batch * heads * seq_q * head_dim];
    let mut lse = vec![0.0f32; batch * heads * seq_q];

    for b in 0..batch {
        for h in 0..heads {
            let bh = b * heads + h;
            let q_bh = bh * seq_q * head_dim;
            let kv_bh = bh * seq_kv * head_dim;
            let lse_bh = bh * seq_q;

            // Process query tiles [q_start .. q_end)
            let mut q_start = 0usize;
            while q_start < seq_q {
                let q_end = (q_start + block_q).min(seq_q);
                let q_len = q_end - q_start;

                // Per-query-row running stats inside tile: max m_i, denominator l_i, unnormalized o_i
                let mut m_tile = vec![f32::NEG_INFINITY; q_len];
                let mut l_tile = vec![0.0f32; q_len];
                let mut o_tile = vec![0.0f32; q_len * head_dim];

                // Sweep KV tiles [kv_start .. kv_end)
                let mut kv_start = 0usize;
                while kv_start < seq_kv {
                    if cfg.causal && kv_start >= q_end {
                        // Entire KV tile is strictly in the future for all queries in this tile
                        break;
                    }
                    let kv_end = (kv_start + block_kv).min(seq_kv);

                    for qi in 0..q_len {
                        let q_pos = q_start + qi;
                        let q_row = q_bh + q_pos * head_dim;
                        let mut m_prev = m_tile.get(qi).copied().unwrap_or(f32::NEG_INFINITY);
                        let mut l_prev = l_tile.get(qi).copied().unwrap_or(0.0);

                        // Pass 1 over tile: compute dot products & tile max
                        let mut m_block = m_prev;
                        let mut scores = Vec::with_capacity(kv_end - kv_start);
                        for k_pos in kv_start..kv_end {
                            if cfg.causal && k_pos > q_pos {
                                scores.push(f32::NEG_INFINITY);
                                continue;
                            }
                            let k_row = kv_bh + k_pos * head_dim;
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                let qv = q_f32.get(q_row + d).copied().unwrap_or(0.0);
                                let kv = k_f32.get(k_row + d).copied().unwrap_or(0.0);
                                dot += qv * kv;
                            }
                            let s = dot * scale;
                            if s > m_block {
                                m_block = s;
                            }
                            scores.push(s);
                        }

                        if !m_block.is_finite() {
                            continue;
                        }

                        // Rescale existing accumulator by exp(m_prev - m_block)
                        let alpha = if m_prev.is_finite() {
                            (m_prev - m_block).exp()
                        } else {
                            0.0
                        };
                        l_prev *= alpha;
                        let o_row_off = qi * head_dim;
                        for d in 0..head_dim {
                            if let Some(slot) = o_tile.get_mut(o_row_off + d) {
                                *slot *= alpha;
                            }
                        }

                        // Pass 2 over tile: accumulate exp(s - m_block) * V
                        for (kj, &s) in scores.iter().enumerate() {
                            if !s.is_finite() {
                                continue;
                            }
                            let p = (s - m_block).exp();
                            l_prev += p;
                            let v_row = kv_bh + (kv_start + kj) * head_dim;
                            for d in 0..head_dim {
                                let vv = v_f32.get(v_row + d).copied().unwrap_or(0.0);
                                if let Some(slot) = o_tile.get_mut(o_row_off + d) {
                                    *slot += p * vv;
                                }
                            }
                        }

                        m_prev = m_block;
                        if let Some(slot) = m_tile.get_mut(qi) {
                            *slot = m_prev;
                        }
                        if let Some(slot) = l_tile.get_mut(qi) {
                            *slot = l_prev;
                        }
                    }

                    kv_start = kv_end;
                }

                // Finalize normalized output tile and log-sum-exp
                for qi in 0..q_len {
                    let q_pos = q_start + qi;
                    let l_i = l_tile.get(qi).copied().unwrap_or(1.0).max(1e-12);
                    let m_i = m_tile.get(qi).copied().unwrap_or(0.0);
                    if let Some(slot) = lse.get_mut(lse_bh + q_pos) {
                        *slot = m_i + l_i.ln();
                    }
                    let inv_l = 1.0 / l_i;
                    let dst_off = q_bh + q_pos * head_dim;
                    let src_off = qi * head_dim;
                    for d in 0..head_dim {
                        let ov = o_tile.get(src_off + d).copied().unwrap_or(0.0) * inv_l;
                        if let Some(slot) = out_f32.get_mut(dst_off + d) {
                            *slot = ov;
                        }
                    }
                }

                q_start = q_end;
            }
        }
    }

    let out_tensor = from_f32_to_dtype(&out_f32, vec![batch, heads, seq_q, head_dim], dtype, backend)?;
    Ok(FlashAttnOutput {
        out: out_tensor,
        logsumexp: lse,
    })
}

/// Memory-efficient FlashAttention-2 recomputing backward pass.
///
/// Recomputes attention probabilities on-the-fly from `(Q, K, V, O, logsumexp)` in tiles
/// and returns `(dQ, dK, dV)` without storing the `T x T` attention matrix.
pub fn flash_attention_backward<B: Backend>(
    q: &Tensor<B>,
    k: &Tensor<B>,
    v: &Tensor<B>,
    fwd: &FlashAttnOutput<B>,
    d_out: &Tensor<B>,
    cfg: FlashAttnConfig,
) -> Result<(Tensor<B>, Tensor<B>, Tensor<B>)> {
    validate_qkv_shapes(q, k, v)?;
    let batch = q.shape().dim(0)?;
    let heads = q.shape().dim(1)?;
    let seq_q = q.shape().dim(2)?;
    let head_dim = q.shape().dim(3)?;
    let seq_kv = k.shape().dim(2)?;
    let dtype = q.dtype();
    let backend = q.backend().clone();

    let q_f32 = to_f32_flat(q)?;
    let k_f32 = to_f32_flat(k)?;
    let v_f32 = to_f32_flat(v)?;
    let o_f32 = to_f32_flat(&fwd.out)?;
    let do_f32 = to_f32_flat(d_out)?;

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut dq = vec![0.0f32; q_f32.len()];
    let mut dk = vec![0.0f32; k_f32.len()];
    let mut dv = vec![0.0f32; v_f32.len()];

    for b in 0..batch {
        for h in 0..heads {
            let bh = b * heads + h;
            let q_bh = bh * seq_q * head_dim;
            let kv_bh = bh * seq_kv * head_dim;
            let lse_bh = bh * seq_q;

            // Precompute D_i = sum_d (dO_i * O_i) per query row: O(T_q)
            let mut d_vec = vec![0.0f32; seq_q];
            for q_pos in 0..seq_q {
                let off = q_bh + q_pos * head_dim;
                let mut acc = 0.0f32;
                for d in 0..head_dim {
                    acc += do_f32.get(off + d).copied().unwrap_or(0.0)
                        * o_f32.get(off + d).copied().unwrap_or(0.0);
                }
                if let Some(slot) = d_vec.get_mut(q_pos) {
                    *slot = acc;
                }
            }

            // Recompute P_ij = exp(q_i . k_j * scale - L_i) on-the-fly without storing T x T
            for q_pos in 0..seq_q {
                let q_row = q_bh + q_pos * head_dim;
                let l_i = fwd.logsumexp.get(lse_bh + q_pos).copied().unwrap_or(0.0);
                let d_i = d_vec.get(q_pos).copied().unwrap_or(0.0);

                let kv_limit = if cfg.causal {
                    (q_pos + 1).min(seq_kv)
                } else {
                    seq_kv
                };

                for k_pos in 0..kv_limit {
                    let k_row = kv_bh + k_pos * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_f32.get(q_row + d).copied().unwrap_or(0.0)
                            * k_f32.get(k_row + d).copied().unwrap_or(0.0);
                    }
                    let p_ij = (dot * scale - l_i).exp();

                    // dV_j += P_ij * dO_i  and  dP_ij = dO_i . V_j
                    let mut dp_ij = 0.0f32;
                    for d in 0..head_dim {
                        let do_v = do_f32.get(q_row + d).copied().unwrap_or(0.0);
                        let v_v = v_f32.get(k_row + d).copied().unwrap_or(0.0);
                        dp_ij += do_v * v_v;
                        if let Some(slot) = dv.get_mut(k_row + d) {
                            *slot += p_ij * do_v;
                        }
                    }

                    // dS_ij = P_ij * (dP_ij - D_i) * scale
                    let ds_ij = p_ij * (dp_ij - d_i) * scale;
                    for d in 0..head_dim {
                        let kv = k_f32.get(k_row + d).copied().unwrap_or(0.0);
                        let qv = q_f32.get(q_row + d).copied().unwrap_or(0.0);
                        if let Some(slot) = dq.get_mut(q_row + d) {
                            *slot += ds_ij * kv;
                        }
                        if let Some(slot) = dk.get_mut(k_row + d) {
                            *slot += ds_ij * qv;
                        }
                    }
                }
            }
        }
    }

    let dq_t = from_f32_to_dtype(&dq, vec![batch, heads, seq_q, head_dim], dtype, backend.clone())?;
    let dk_t = from_f32_to_dtype(&dk, vec![batch, heads, seq_kv, head_dim], dtype, backend.clone())?;
    let dv_t = from_f32_to_dtype(&dv, vec![batch, heads, seq_kv, head_dim], dtype, backend)?;
    Ok((dq_t, dk_t, dv_t))
}

fn validate_qkv_shapes<B: Backend>(q: &Tensor<B>, k: &Tensor<B>, v: &Tensor<B>) -> Result<()> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(Error::InvalidRank {
            context: "flash_attention",
            rank: q.rank(),
            expected: 4,
        });
    }
    if k.dims() != v.dims()
        || q.shape().dim(0)? != k.shape().dim(0)?
        || q.shape().dim(1)? != k.shape().dim(1)?
        || q.shape().dim(3)? != k.shape().dim(3)?
    {
        return Err(Error::ShapeMismatch {
            context: "flash_attention Q/K/V dimensions",
            expected: q.dims().to_vec(),
            actual: k.dims().to_vec(),
        });
    }
    Ok(())
}

fn to_f32_flat<B: Backend>(t: &Tensor<B>) -> Result<Vec<f32>> {
    if t.dtype() == DType::F32 {
        t.to_f32_vec()
    } else {
        t.to_dtype(DType::F32)?.to_f32_vec()
    }
}

fn from_f32_to_dtype<B: Backend>(
    data: &[f32],
    shape: Vec<usize>,
    dtype: DType,
    backend: B,
) -> Result<Tensor<B>> {
    let t = Tensor::from_f32_on(data, shape, backend)?;
    if dtype == DType::F32 {
        Ok(t)
    } else {
        t.to_dtype(dtype)
    }
}
