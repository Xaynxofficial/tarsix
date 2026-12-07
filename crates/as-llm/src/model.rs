//! Independent Llama-style Transformer Decoder LLM (`RmsNorm` + `RoPE` + `KvCache` + `SwiGLU`).

use as_core::{DType, Error, Result};
use as_io::SafeTensors;
use as_nn::{Rng, xavier_uniform};
use as_tensor::Tensor;

use crate::kv_cache::KvCache;
use crate::paged_kv::{PagedKvCache, PagedKvConfig};
use crate::quant::Q4Linear;
use crate::rope::RoPECache;
use crate::sampler::{SamplingConfig, sample_next_token};

/// Configuration for a Transformer decoder language model (supports MHA, MQA, and Llama-3/Qwen GQA).
#[derive(Debug, Clone)]
pub struct LlmConfig {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Model hidden / embedding dimension.
    pub hidden_size: usize,
    /// Number of stacked decoder layers.
    pub num_layers: usize,
    /// Number of query attention heads (must divide `hidden_size` evenly, and `head_dim` must be even).
    pub num_heads: usize,
    /// Number of Key/Value heads for Grouped-Query Attention (must divide `num_heads` evenly).
    /// Equal to `num_heads` for standard MHA, `< num_heads` for GQA (Llama-3 / Qwen).
    pub num_kv_heads: usize,
    /// SwiGLU feed-forward intermediate dimension.
    pub intermediate_size: usize,
    /// Maximum supported context length.
    pub max_seq_len: usize,
    /// RMSNorm epsilon.
    pub rms_norm_eps: f64,
    /// RoPE base frequency (`theta`).
    pub rope_theta: f64,
}

#[derive(Debug, Clone)]
enum LinearWeight {
    Dense(Tensor),
    Q4(Q4Linear),
}

impl LinearWeight {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(w) => linear_no_bias(x, w),
            Self::Q4(q) => q.forward(x),
        }
    }

    fn forward_opt_bias(&self, x: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        let out = self.forward(x)?;
        match bias {
            Some(b) => out.add(b),
            None => Ok(out),
        }
    }

    fn quantize_to_q4(&mut self) -> Result<()> {
        if let Self::Dense(w) = self {
            let q4 = Q4Linear::from_f32_weight(w)?;
            *self = Self::Q4(q4);
        }
        Ok(())
    }

    fn storage_bytes(&self) -> usize {
        match self {
            Self::Dense(w) => w.numel() * DType::F32.size_in_bytes(),
            Self::Q4(q) => q.storage_bytes(),
        }
    }

    fn is_q4(&self) -> bool {
        matches!(self, Self::Q4(_))
    }

    fn load_dense(&mut self, src: &Tensor, name: &str) -> Result<()> {
        match self {
            Self::Dense(dst) => {
                validate_same_shape(src, dst, name)?;
                *dst = src.to_dtype(DType::F32)?;
                Ok(())
            }
            Self::Q4(_) => {
                let dense = src.to_dtype(DType::F32)?;
                *self = Self::Q4(Q4Linear::from_f32_weight(&dense)?);
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone)]
struct DecoderLayer {
    attn_norm: Tensor,        // [hidden]
    w_q: LinearWeight,        // [hidden, hidden]
    b_q: Option<Tensor>,      // [hidden] (used by Qwen2 / Qwen2.5)
    w_k: LinearWeight,        // [kv_dim, hidden]
    b_k: Option<Tensor>,      // [kv_dim]
    w_v: LinearWeight,        // [kv_dim, hidden]
    b_v: Option<Tensor>,      // [kv_dim]
    w_o: LinearWeight,        // [hidden, hidden]
    ffn_norm: Tensor,         // [hidden]
    w_gate: LinearWeight,     // [intermediate, hidden]
    w_up: LinearWeight,       // [intermediate, hidden]
    w_down: LinearWeight,     // [hidden, intermediate]
}

/// Complete autoregressive Transformer decoder language model.
#[derive(Debug, Clone)]
pub struct LlmModel {
    config: LlmConfig,
    token_embeddings: Tensor, // [vocab_size, hidden_size]
    layers: Vec<DecoderLayer>,
    final_norm: Tensor,       // [hidden_size]
    lm_head: LinearWeight,    // [vocab_size, hidden_size]
    rope: RoPECache,
}

impl LlmModel {
    /// Constructs a deterministically initialized [`LlmModel`] from `config` and `seed`.
    pub fn new(config: LlmConfig, seed: u64) -> Result<Self> {
        if config.num_heads == 0 || config.hidden_size % config.num_heads != 0 {
            return Err(Error::InvalidArgument {
                context: "LlmModel::new",
                reason: "hidden_size must be divisible by num_heads".to_owned(),
            });
        }
        if config.num_kv_heads == 0 || config.num_heads % config.num_kv_heads != 0 {
            return Err(Error::InvalidArgument {
                context: "LlmModel::new",
                reason: "num_heads must be divisible by num_kv_heads (GQA constraint)".to_owned(),
            });
        }
        let head_dim = config.hidden_size / config.num_heads;
        let kv_dim = config.num_kv_heads * head_dim;
        let rope = RoPECache::new(config.max_seq_len, head_dim, config.rope_theta)?;
        let mut rng = Rng::from_seed(seed);

        let token_embeddings = xavier_uniform(
            vec![config.vocab_size, config.hidden_size],
            config.vocab_size,
            config.hidden_size,
            DType::F32,
            &mut rng,
        )?;
        let lm_head = LinearWeight::Dense(xavier_uniform(
            vec![config.vocab_size, config.hidden_size],
            config.hidden_size,
            config.vocab_size,
            DType::F32,
            &mut rng,
        )?);
        let final_norm = Tensor::ones(vec![config.hidden_size], DType::F32)?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            layers.push(DecoderLayer {
                attn_norm: Tensor::ones(vec![config.hidden_size], DType::F32)?,
                w_q: LinearWeight::Dense(xavier_uniform(
                    vec![config.hidden_size, config.hidden_size],
                    config.hidden_size,
                    config.hidden_size,
                    DType::F32,
                    &mut rng,
                )?),
                b_q: None,
                w_k: LinearWeight::Dense(xavier_uniform(
                    vec![kv_dim, config.hidden_size],
                    config.hidden_size,
                    kv_dim,
                    DType::F32,
                    &mut rng,
                )?),
                b_k: None,
                w_v: LinearWeight::Dense(xavier_uniform(
                    vec![kv_dim, config.hidden_size],
                    config.hidden_size,
                    kv_dim,
                    DType::F32,
                    &mut rng,
                )?),
                b_v: None,
                w_o: LinearWeight::Dense(xavier_uniform(
                    vec![config.hidden_size, config.hidden_size],
                    config.hidden_size,
                    config.hidden_size,
                    DType::F32,
                    &mut rng,
                )?),
                ffn_norm: Tensor::ones(vec![config.hidden_size], DType::F32)?,
                w_gate: LinearWeight::Dense(xavier_uniform(
                    vec![config.intermediate_size, config.hidden_size],
                    config.hidden_size,
                    config.intermediate_size,
                    DType::F32,
                    &mut rng,
                )?),
                w_up: LinearWeight::Dense(xavier_uniform(
                    vec![config.intermediate_size, config.hidden_size],
                    config.hidden_size,
                    config.intermediate_size,
                    DType::F32,
                    &mut rng,
                )?),
                w_down: LinearWeight::Dense(xavier_uniform(
                    vec![config.hidden_size, config.intermediate_size],
                    config.intermediate_size,
                    config.hidden_size,
                    DType::F32,
                    &mut rng,
                )?),
            });
        }

        Ok(Self {
            config,
            token_embeddings,
            layers,
            final_norm,
            lm_head,
            rope,
        })
    }

    /// Loads matching model weights from a [`SafeTensors`] archive (architecture adapter).
    pub fn load_from_safetensors(&mut self, archive: &SafeTensors) -> Result<()> {
        if let Some(t) = archive.tensors.get("model.embed_tokens.weight") {
            validate_same_shape(t, &self.token_embeddings, "model.embed_tokens.weight")?;
            self.token_embeddings = t.to_dtype(DType::F32)?;
        }
        if let Some(t) = archive.tensors.get("model.norm.weight") {
            validate_same_shape(t, &self.final_norm, "model.norm.weight")?;
            self.final_norm = t.to_dtype(DType::F32)?;
        }
        if let Some(t) = archive.tensors.get("lm_head.weight") {
            self.lm_head.load_dense(t, "lm_head.weight")?;
        } else if archive.tensors.contains_key("model.embed_tokens.weight") {
            // Tied word embeddings (used by SmolLM2, Qwen2.5-0.5B, Gemma, etc.)
            self.lm_head = LinearWeight::Dense(self.token_embeddings.clone());
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let load_norm = |suffix: &str, target: &mut Tensor| -> Result<()> {
                let key = format!("model.layers.{i}.{suffix}");
                if let Some(t) = archive.tensors.get(&key) {
                    validate_same_shape(t, target, &key)?;
                    *target = t.to_dtype(DType::F32)?;
                }
                Ok(())
            };
            let load_lin = |suffix: &str, target: &mut LinearWeight| -> Result<()> {
                let key = format!("model.layers.{i}.{suffix}");
                if let Some(t) = archive.tensors.get(&key) {
                    target.load_dense(t, &key)?;
                }
                Ok(())
            };
            load_norm("input_layernorm.weight", &mut layer.attn_norm)?;
            load_lin("self_attn.q_proj.weight", &mut layer.w_q)?;
            load_lin("self_attn.k_proj.weight", &mut layer.w_k)?;
            load_lin("self_attn.v_proj.weight", &mut layer.w_v)?;
            load_lin("self_attn.o_proj.weight", &mut layer.w_o)?;
            load_norm("post_attention_layernorm.weight", &mut layer.ffn_norm)?;
            load_lin("mlp.gate_proj.weight", &mut layer.w_gate)?;
            load_lin("mlp.up_proj.weight", &mut layer.w_up)?;
            load_lin("mlp.down_proj.weight", &mut layer.w_down)?;

            // Optional Q/K/V biases (Qwen2 / Qwen2.5 architectures)
            for (suffix, slot) in [
                ("self_attn.q_proj.bias", &mut layer.b_q),
                ("self_attn.k_proj.bias", &mut layer.b_k),
                ("self_attn.v_proj.bias", &mut layer.b_v),
            ] {
                let key = format!("model.layers.{i}.{suffix}");
                if let Some(t) = archive.tensors.get(&key) {
                    *slot = Some(t.to_dtype(DType::F32)?);
                }
            }
        }
        Ok(())
    }

    /// Returns the model's [`LlmConfig`].
    pub fn config(&self) -> &LlmConfig {
        &self.config
    }

    /// Quantizes all decoder linear projections (`q/k/v/o/gate/up/down`) and `lm_head`
    /// in-place to 4-bit block-wise [`Q4Linear`], reducing weight memory by ~6–7x and
    /// enabling fused on-the-fly Q4 MatVec decoding.
    pub fn quantize_q4(&mut self) -> Result<()> {
        for layer in &mut self.layers {
            layer.w_q.quantize_to_q4()?;
            layer.w_k.quantize_to_q4()?;
            layer.w_v.quantize_to_q4()?;
            layer.w_o.quantize_to_q4()?;
            layer.w_gate.quantize_to_q4()?;
            layer.w_up.quantize_to_q4()?;
            layer.w_down.quantize_to_q4()?;
        }
        self.lm_head.quantize_to_q4()?;
        Ok(())
    }

    /// Returns `true` if the model's linear projections are stored in 4-bit `Q4Linear` format.
    pub fn is_quantized_q4(&self) -> bool {
        self.lm_head.is_q4()
    }

    /// Returns total model parameter storage size in bytes (embeddings + norms + linear weights).
    pub fn weight_bytes(&self) -> usize {
        let mut bytes = self.token_embeddings.numel() * DType::F32.size_in_bytes()
            + self.final_norm.numel() * DType::F32.size_in_bytes()
            + self.lm_head.storage_bytes();
        for layer in &self.layers {
            bytes += layer.attn_norm.numel() * DType::F32.size_in_bytes();
            bytes += layer.ffn_norm.numel() * DType::F32.size_in_bytes();
            bytes += layer.w_q.storage_bytes()
                + layer.w_k.storage_bytes()
                + layer.w_v.storage_bytes()
                + layer.w_o.storage_bytes()
                + layer.w_gate.storage_bytes()
                + layer.w_up.storage_bytes()
                + layer.w_down.storage_bytes();
            for b in [&layer.b_q, &layer.b_k, &layer.b_v].into_iter().flatten() {
                bytes += b.numel() * DType::F32.size_in_bytes();
            }
        }
        bytes
    }

    /// Allocates a fresh [`KvCache`] sized for this model (`num_kv_heads` for GQA memory savings).
    pub fn new_kv_cache(&self, batch_size: usize) -> KvCache {
        let head_dim = self.config.hidden_size / self.config.num_heads;
        KvCache::new(
            self.config.num_layers,
            batch_size,
            self.config.num_kv_heads,
            head_dim,
            self.config.max_seq_len,
        )
    }

    /// Allocates a fresh FP32 [`PagedKvCache`] block pool sized for this model.
    pub fn new_paged_kv_cache(
        &self,
        block_size: usize,
        num_blocks: usize,
    ) -> Result<PagedKvCache> {
        let head_dim = self.config.hidden_size / self.config.num_heads;
        PagedKvCache::new(PagedKvConfig {
            num_layers: self.config.num_layers,
            num_kv_heads: self.config.num_kv_heads,
            head_dim,
            block_size,
            num_blocks,
        })
    }

    /// Allocates a fresh IEEE-754 FP16 [`PagedKvCache`] block pool (2x lower KV memory footprint).
    pub fn new_paged_kv_cache_f16(
        &self,
        block_size: usize,
        num_blocks: usize,
    ) -> Result<PagedKvCache> {
        let head_dim = self.config.hidden_size / self.config.num_heads;
        PagedKvCache::new_f16(PagedKvConfig {
            num_layers: self.config.num_layers,
            num_kv_heads: self.config.num_kv_heads,
            head_dim,
            block_size,
            num_blocks,
        })
    }

    /// Runs a forward pass over `token_ids` for sequence `seq_id` backed by [`PagedKvCache`].
    ///
    /// Supports both multi-token prefill (with automatic causal ordering as each token is
    /// appended before attending) and 1-token incremental decode, using native GQA
    /// single-pass Online Softmax PagedAttention without KV head expansion.
    pub fn forward_paged(
        &self,
        token_ids: &[usize],
        seq_id: u64,
        paged_cache: &mut PagedKvCache,
    ) -> Result<Tensor> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(Error::InvalidArgument {
                context: "LlmModel::forward_paged",
                reason: "token_ids cannot be empty".to_owned(),
            });
        }
        let head_dim = self.config.hidden_size / self.config.num_heads;
        let cache_cfg = paged_cache.config();
        if cache_cfg.num_layers != self.config.num_layers
            || cache_cfg.num_kv_heads != self.config.num_kv_heads
            || cache_cfg.head_dim != head_dim
        {
            return Err(Error::InvalidArgument {
                context: "LlmModel::forward_paged",
                reason: "PagedKvCache configuration does not match LlmModel dimensions".to_owned(),
            });
        }

        let pos_offset = paged_cache.seq_len(seq_id, 0)?;
        let end_pos = pos_offset
            .checked_add(seq_len)
            .ok_or(Error::ArithmeticOverflow {
                context: "LlmModel::forward_paged seq_len",
            })?;
        if end_pos > self.config.max_seq_len {
            return Err(Error::InvalidArgument {
                context: "LlmModel::forward_paged",
                reason: format!(
                    "sequence length {end_pos} exceeds model max_seq_len {}",
                    self.config.max_seq_len
                ),
            });
        }

        let mut h = embed_lookup(&self.token_embeddings, token_ids, self.config.hidden_size)?;
        let kv_dim = self.config.num_kv_heads * head_dim;
        let group_size = self.config.num_heads / self.config.num_kv_heads;
        let group_stride = group_size * head_dim;
        let mut attn_buf = vec![0.0f32; seq_len * self.config.hidden_size];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // 1. Pre-Attention RMSNorm
            let normed = rms_norm(&h, &layer.attn_norm, self.config.rms_norm_eps)?;

            // 2. Q, K, V projections
            let q = layer
                .w_q
                .forward_opt_bias(&normed, layer.b_q.as_ref())?
                .reshape(vec![1, seq_len, self.config.num_heads, head_dim])?
                .transpose(1, 2)?; // [1, H, T, Hd]
            let k = layer
                .w_k
                .forward_opt_bias(&normed, layer.b_k.as_ref())?
                .reshape(vec![1, seq_len, self.config.num_kv_heads, head_dim])?
                .transpose(1, 2)?; // [1, H_kv, T, Hd]
            let v = layer
                .w_v
                .forward_opt_bias(&normed, layer.b_v.as_ref())?
                .reshape(vec![1, seq_len, self.config.num_kv_heads, head_dim])?
                .transpose(1, 2)?;

            // 3. Apply RoPE at pos_offset and lay out as [T, H, Hd] / [T, H_kv * Hd]
            let q_rot = self.rope.apply(&q, pos_offset)?.transpose(1, 2)?.to_f32_vec()?;
            let k_rot = self.rope.apply(&k, pos_offset)?.transpose(1, 2)?.to_f32_vec()?;
            let v_flat = v.transpose(1, 2)?.to_f32_vec()?;

            // 4. Append each token into PagedKvCache and run native GQA PagedAttention
            //    (appending token t before attending enforces exact causal masking).
            for t in 0..seq_len {
                let kv_off = t * kv_dim;
                let k_t = k_rot
                    .get(kv_off..kv_off + kv_dim)
                    .ok_or(Error::InternalInvariant {
                        message: "forward_paged k_t slice bounds",
                    })?;
                let v_t = v_flat
                    .get(kv_off..kv_off + kv_dim)
                    .ok_or(Error::InternalInvariant {
                        message: "forward_paged v_t slice bounds",
                    })?;
                paged_cache.append_token_kv(seq_id, layer_idx, k_t, v_t)?;

                let q_tok_off = t * self.config.hidden_size;
                for kv_h in 0..self.config.num_kv_heads {
                    let grp_start = q_tok_off + kv_h * group_stride;
                    let grp_end = grp_start + group_stride;
                    let q_group =
                        q_rot
                            .get(grp_start..grp_end)
                            .ok_or(Error::InternalInvariant {
                                message: "forward_paged q_group slice bounds",
                            })?;
                    let out_group =
                        attn_buf
                            .get_mut(grp_start..grp_end)
                            .ok_or(Error::InternalInvariant {
                                message: "forward_paged out_group slice bounds",
                            })?;
                    paged_cache.paged_attention_gqa_into(
                        seq_id,
                        layer_idx,
                        kv_h,
                        q_group,
                        out_group,
                    )?;
                }
            }

            let attn_out = Tensor::from_f32(&attn_buf, vec![1, seq_len, self.config.hidden_size])?;
            let proj = layer.w_o.forward(&attn_out)?;
            h = h.add(&proj)?;

            // 5. Pre-FFN RMSNorm + SwiGLU FFN
            let normed2 = rms_norm(&h, &layer.ffn_norm, self.config.rms_norm_eps)?;
            let gate = silu_tensor(&layer.w_gate.forward(&normed2)?)?;
            let up = layer.w_up.forward(&normed2)?;
            let ffn = layer.w_down.forward(&gate.mul(&up)?)?;
            h = h.add(&ffn)?;
        }

        let final_h = rms_norm(&h, &self.final_norm, self.config.rms_norm_eps)?;
        self.lm_head.forward(&final_h)
    }

    /// Runs a forward pass over `token_ids` (batch size 1, length `seq_len`),
    /// optionally updating `kv_cache`, and returns logits of shape `[1, seq_len, vocab_size]`.
    pub fn forward(&self, token_ids: &[usize], kv_cache: Option<&mut KvCache>) -> Result<Tensor> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(Error::InvalidArgument {
                context: "LlmModel::forward",
                reason: "token_ids cannot be empty".to_owned(),
            });
        }
        let pos_offset = kv_cache.as_ref().map_or(0, |c| c.seq_len());
        let mut h = embed_lookup(&self.token_embeddings, token_ids, self.config.hidden_size)?;

        let mut kv_opt = kv_cache;
        let head_dim = self.config.hidden_size / self.config.num_heads;
        let scale = Tensor::full(vec![], 1.0 / (head_dim as f64).sqrt(), DType::F32)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // 1. Pre-Attention RMSNorm
            let normed = rms_norm(&h, &layer.attn_norm, self.config.rms_norm_eps)?;

            // 2. Q, K, V projections (GQA + optional Qwen2 biases)
            let q = layer
                .w_q
                .forward_opt_bias(&normed, layer.b_q.as_ref())?
                .reshape(vec![1, seq_len, self.config.num_heads, head_dim])?
                .transpose(1, 2)?; // [1, H, T, Hd]
            let k = layer
                .w_k
                .forward_opt_bias(&normed, layer.b_k.as_ref())?
                .reshape(vec![1, seq_len, self.config.num_kv_heads, head_dim])?
                .transpose(1, 2)?; // [1, H_kv, T, Hd]
            let v = layer
                .w_v
                .forward_opt_bias(&normed, layer.b_v.as_ref())?
                .reshape(vec![1, seq_len, self.config.num_kv_heads, head_dim])?
                .transpose(1, 2)?;

            // 3. Apply RoPE at pos_offset
            let q_rot = self.rope.apply(&q, pos_offset)?;
            let k_rot = self.rope.apply(&k, pos_offset)?;

            // 4. Update or bypass KV-Cache
            let (k_cached, v_cached) = if let Some(cache) = kv_opt.as_deref_mut() {
                cache.append(layer_idx, &k_rot, &v)?
            } else {
                (k_rot, v)
            };
            let total_seq = k_cached.shape().dim(2)?;

            // 5. GQA head expansion: repeat KV heads to match query heads when num_kv_heads < num_heads
            let group_size = self.config.num_heads / self.config.num_kv_heads;
            let k_full = repeat_kv_heads(&k_cached, group_size)?;
            let v_full = repeat_kv_heads(&v_cached, group_size)?;

            // 5. Scaled Dot-Product Causal Attention
            let kt = k_full.transpose(2, 3)?;
            let mut scores = q_rot.matmul(&kt)?.mul(&scale)?; // [1, H, T, total_seq]
            if seq_len > 1 {
                let mask = causal_mask(seq_len, total_seq, pos_offset)?;
                scores = scores.add(&mask)?;
            }
            let probs = softmax_last(&scores)?;
            let attn_out = probs
                .matmul(&v_full)?
                .transpose(1, 2)?
                .reshape(vec![1, seq_len, self.config.hidden_size])?;
            let proj = layer.w_o.forward(&attn_out)?;
            h = h.add(&proj)?;

            // 6. Pre-FFN RMSNorm + SwiGLU FFN
            let normed2 = rms_norm(&h, &layer.ffn_norm, self.config.rms_norm_eps)?;
            let gate = silu_tensor(&layer.w_gate.forward(&normed2)?)?;
            let up = layer.w_up.forward(&normed2)?;
            let ffn = layer.w_down.forward(&gate.mul(&up)?)?;
            h = h.add(&ffn)?;
        }

        let final_h = rms_norm(&h, &self.final_norm, self.config.rms_norm_eps)?;
        self.lm_head.forward(&final_h)
    }

    /// Runs autoregressive streaming generation using KV-Cache, invoking `on_token`
    /// for every newly generated token until `max_new_tokens`, `eos_id`, or `on_token` returns `false`.
    pub fn generate_stream<F>(
        &self,
        prompt_ids: &[usize],
        max_new_tokens: usize,
        eos_id: usize,
        sampling: SamplingConfig,
        rng: &mut Rng,
        mut on_token: F,
    ) -> Result<Vec<usize>>
    where
        F: FnMut(usize) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(Error::InvalidArgument {
                context: "LlmModel::generate_stream",
                reason: "prompt_ids cannot be empty".to_owned(),
            });
        }
        let mut cache = self.new_kv_cache(1);
        let mut history = prompt_ids.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);

        // Prefill prompt into KV-Cache
        let mut logits = self.forward(prompt_ids, Some(&mut cache))?;

        for _ in 0..max_new_tokens {
            let last_logits = extract_last_token_logits(&logits, self.config.vocab_size)?;
            let next_tok = sample_next_token(&last_logits, &history, sampling, rng)?;
            history.push(next_tok);
            generated.push(next_tok);

            let keep_going = on_token(next_tok);
            if !keep_going || next_tok == eos_id || cache.seq_len() >= self.config.max_seq_len {
                break;
            }
            // Incremental 1-token decode step
            logits = self.forward(&[next_tok], Some(&mut cache))?;
        }

        Ok(generated)
    }
}

fn validate_same_shape(src: &Tensor, dst: &Tensor, name: &str) -> Result<()> {
    if src.shape() != dst.shape() {
        return Err(Error::ShapeMismatch {
            context: if name.is_empty() {
                "LlmModel weight"
            } else {
                "LlmModel::load_from_safetensors"
            },
            expected: dst.dims().to_vec(),
            actual: src.dims().to_vec(),
        });
    }
    Ok(())
}

fn embed_lookup(table: &Tensor, ids: &[usize], hidden_size: usize) -> Result<Tensor> {
    let vocab_size = table.shape().dim(0)?;
    let raw = table.to_f32_vec()?;
    let mut out = Vec::with_capacity(ids.len() * hidden_size);
    for &id in ids {
        if id >= vocab_size {
            return Err(Error::IndexOutOfBounds {
                index: id,
                len: vocab_size,
            });
        }
        let start = id * hidden_size;
        let end = start + hidden_size;
        let row = raw.get(start..end).ok_or(Error::IndexOutOfBounds {
            index: end,
            len: raw.len(),
        })?;
        out.extend_from_slice(row);
    }
    Tensor::from_f32(&out, vec![1, ids.len(), hidden_size])
}

fn linear_no_bias(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let wt = weight.transpose(0, 1)?;
    x.matmul(&wt)
}

fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let last_axis = x.rank().saturating_sub(1);
    let sq = x.mul(x)?;
    let ms = sq.mean_axis(last_axis, true)?;
    let eps_t = Tensor::full(vec![], eps, DType::F32)?;
    let rms = ms.add(&eps_t)?.sqrt()?;
    x.div(&rms)?.mul(weight)
}

fn silu_tensor(x: &Tensor) -> Result<Tensor> {
    let vals: Vec<f32> = x
        .to_f32_vec()?
        .into_iter()
        .map(|v| v / (1.0 + (-v).exp()))
        .collect();
    Tensor::from_f32(&vals, x.dims().to_vec())
}

fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let last_axis = x.rank().saturating_sub(1);
    let max_v = x.max_axis(last_axis, true)?;
    let shifted = x.sub(&max_v)?;
    let exps = shifted.exp()?;
    let sums = exps.sum_axis(last_axis, true)?;
    exps.div(&sums)
}

fn causal_mask(seq_len: usize, total_seq: usize, pos_offset: usize) -> Result<Tensor> {
    let mut mask = vec![0.0f32; seq_len * total_seq];
    for i in 0..seq_len {
        let abs_pos = pos_offset + i;
        for j in (abs_pos + 1)..total_seq {
            if let Some(slot) = mask.get_mut(i * total_seq + j) {
                *slot = -1e9;
            }
        }
    }
    Tensor::from_f32(&mask, vec![1, 1, seq_len, total_seq])
}

fn extract_last_token_logits(logits: &Tensor, vocab_size: usize) -> Result<Vec<f32>> {
    let seq_len = logits.shape().dim(1)?;
    let all = logits.to_f32_vec()?;
    let start = (seq_len - 1) * vocab_size;
    let end = start + vocab_size;
    let slice = all.get(start..end).ok_or(Error::IndexOutOfBounds {
        index: end,
        len: all.len(),
    })?;
    Ok(slice.to_vec())
}

/// Expands `[B, H_kv, T, Hd]` to `[B, H_kv * group_size, T, Hd]` for Grouped-Query Attention (GQA).
fn repeat_kv_heads(x: &Tensor, group_size: usize) -> Result<Tensor> {
    if group_size == 1 {
        return Ok(x.clone());
    }
    let b = x.shape().dim(0)?;
    let h_kv = x.shape().dim(1)?;
    let seq = x.shape().dim(2)?;
    let hd = x.shape().dim(3)?;
    let src = x.to_f32_vec()?;
    let head_stride = seq * hd;
    let mut out = Vec::with_capacity(b * h_kv * group_size * head_stride);

    for batch in 0..b {
        for kv_h in 0..h_kv {
            let start = (batch * h_kv + kv_h) * head_stride;
            let end = start + head_stride;
            let slice = src.get(start..end).ok_or(Error::IndexOutOfBounds {
                index: end,
                len: src.len(),
            })?;
            for _ in 0..group_size {
                out.extend_from_slice(slice);
            }
        }
    }
    Tensor::from_f32(&out, vec![b, h_kv * group_size, seq, hd])
}
