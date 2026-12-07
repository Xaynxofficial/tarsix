//! Paged KV-Cache & PagedAttention engine (`PagedKvCache`).
//!
//! Inspired by vLLM's PagedAttention & Automatic Prefix Caching (APC):
//! - Partitions KV-Cache memory into fixed-size physical blocks (`block_size` tokens per block)
//!   inside a flat contiguous arena (`F32` or 2x-compact IEEE-754 `F16`)
//! - Eliminates contiguous pre-allocation fragmentation across concurrent sequences
//! - Supports zero-copy **Prefix Sharing + Copy-on-Write (CoW)** via block reference counting
//! - Supports **Automatic Prefix Caching (APC)** with chained FNV-1a block hashing & LRU eviction
//!   so independent requests sharing a system prompt automatically reuse physical KV pages
//! - Computes exact single-pass Online Softmax **PagedAttention** (single-head & native GQA)
//!   directly over non-contiguous physical pages with zero per-call heap allocations

use std::collections::{BTreeMap, VecDeque};

use as_core::{DType, Error, F16, MemoryLimits, Result};

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

/// Storage precision for physical KV blocks inside [`PagedKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvDType {
    /// 32-bit IEEE-754 float (4 bytes/element).
    #[default]
    F32,
    /// 16-bit IEEE-754 half-precision float (2 bytes/element, 2x KV memory reduction).
    F16,
}

impl KvDType {
    const fn as_core_dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
        }
    }
}

/// Configuration for a [`PagedKvCache`] block pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvConfig {
    /// Number of Transformer decoder layers.
    pub num_layers: usize,
    /// Number of KV attention heads per layer.
    pub num_kv_heads: usize,
    /// Dimension of each attention head.
    pub head_dim: usize,
    /// Number of tokens stored in a single physical KV block (e.g. 16).
    pub block_size: usize,
    /// Total number of physical blocks managed by the pool.
    pub num_blocks: usize,
}

/// Telemetry snapshot of a [`PagedKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedCacheStats {
    /// Total physical blocks in the pool.
    pub total_blocks: usize,
    /// Blocks currently referenced by at least one active sequence.
    pub used_blocks: usize,
    /// Blocks immediately available for allocation (unallocated + evictable APC blocks).
    pub free_blocks: usize,
    /// Physical blocks shared by 2 or more active sequences (prefix sharing / CoW).
    pub shared_blocks: usize,
    /// Active sequences tracked by the page table.
    pub active_sequences: usize,
    /// Content-hashed prefix blocks currently indexed in the Automatic Prefix Cache (APC).
    pub cached_prefix_blocks: usize,
    /// Cumulative number of physical blocks reused via Automatic Prefix Caching.
    pub prefix_cache_hits: usize,
}

impl PagedCacheStats {
    /// Fraction of physical blocks currently in use (`0.0..=1.0`).
    pub fn utilization(&self) -> f64 {
        if self.total_blocks == 0 {
            0.0
        } else {
            (self.used_blocks as f64) / (self.total_blocks as f64)
        }
    }
}

#[derive(Debug)]
enum KvArena {
    F32 { k: Vec<f32>, v: Vec<f32> },
    F16 { k: Vec<F16>, v: Vec<F16> },
}

impl KvArena {
    fn new(dtype: KvDType, elems_per_side: usize) -> Self {
        match dtype {
            KvDType::F32 => Self::F32 {
                k: vec![0.0f32; elems_per_side],
                v: vec![0.0f32; elems_per_side],
            },
            KvDType::F16 => Self::F16 {
                k: vec![F16::ZERO; elems_per_side],
                v: vec![F16::ZERO; elems_per_side],
            },
        }
    }

    fn copy_block(&mut self, src_blk: usize, dst_blk: usize, block_elems: usize) -> Result<()> {
        match self {
            Self::F32 { k, v } => {
                copy_block_in_pool(k, src_blk, dst_blk, block_elems)?;
                copy_block_in_pool(v, src_blk, dst_blk, block_elems)
            }
            Self::F16 { k, v } => {
                copy_block_in_pool(k, src_blk, dst_blk, block_elems)?;
                copy_block_in_pool(v, src_blk, dst_blk, block_elems)
            }
        }
    }

    fn write_token(&mut self, start: usize, k_vec: &[f32], v_vec: &[f32]) -> Result<()> {
        let end = start + k_vec.len();
        match self {
            Self::F32 { k, v } => {
                let k_dst = k.get_mut(start..end).ok_or(Error::InternalInvariant {
                    message: "target physical k slice bounds",
                })?;
                k_dst.copy_from_slice(k_vec);
                let v_dst = v.get_mut(start..end).ok_or(Error::InternalInvariant {
                    message: "target physical v slice bounds",
                })?;
                v_dst.copy_from_slice(v_vec);
            }
            Self::F16 { k, v } => {
                let k_dst = k.get_mut(start..end).ok_or(Error::InternalInvariant {
                    message: "target physical f16 k slice bounds",
                })?;
                for (dst, &src) in k_dst.iter_mut().zip(k_vec.iter()) {
                    *dst = F16::from_f32(src);
                }
                let v_dst = v.get_mut(start..end).ok_or(Error::InternalInvariant {
                    message: "target physical f16 v slice bounds",
                })?;
                for (dst, &src) in v_dst.iter_mut().zip(v_vec.iter()) {
                    *dst = F16::from_f32(src);
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct SequenceEntry {
    /// Ordered list of physical block IDs holding this sequence's tokens.
    block_table: Vec<usize>,
    /// Number of tokens currently populated across all layers.
    seq_len: usize,
    /// Per-layer token counts so multi-layer appends advance consistently.
    layer_lens: Vec<usize>,
}

/// Paged Key-Value Cache with flat contiguous `F32`/`F16` arena, zero-alloc Copy-on-Write
/// prefix sharing, Automatic Prefix Caching (APC) with LRU eviction, and single-pass
/// Online Softmax PagedAttention.
#[derive(Debug)]
pub struct PagedKvCache {
    config: PagedKvConfig,
    kv_dtype: KvDType,
    kv_stride: usize,
    layer_stride: usize,
    block_elems: usize,
    block_bytes: usize,
    pool_bytes: usize,
    block_ref_counts: Vec<usize>,
    block_hashes: Vec<Option<u64>>,
    arena: KvArena,
    free_list: Vec<usize>,
    evictable_lru: VecDeque<usize>,
    prefix_cache: BTreeMap<u64, usize>,
    prefix_cache_hits: usize,
    sequences: BTreeMap<u64, SequenceEntry>,
}

impl PagedKvCache {
    /// Allocates an FP32 [`PagedKvCache`] block pool with `config` under default [`MemoryLimits`].
    pub fn new(config: PagedKvConfig) -> Result<Self> {
        Self::with_dtype_and_limits(config, KvDType::F32, MemoryLimits::default())
    }

    /// Allocates an IEEE-754 FP16 [`PagedKvCache`] block pool (2x lower KV memory footprint).
    pub fn new_f16(config: PagedKvConfig) -> Result<Self> {
        Self::with_dtype_and_limits(config, KvDType::F16, MemoryLimits::default())
    }

    /// Allocates an FP32 [`PagedKvCache`] block pool with `config` enforcing explicit [`MemoryLimits`].
    pub fn with_limits(config: PagedKvConfig, limits: MemoryLimits) -> Result<Self> {
        Self::with_dtype_and_limits(config, KvDType::F32, limits)
    }

    /// Allocates a [`PagedKvCache`] block pool with explicit [`KvDType`] and [`MemoryLimits`].
    pub fn with_dtype_and_limits(
        config: PagedKvConfig,
        kv_dtype: KvDType,
        limits: MemoryLimits,
    ) -> Result<Self> {
        if config.num_layers == 0
            || config.num_kv_heads == 0
            || config.head_dim == 0
            || config.block_size == 0
            || config.num_blocks == 0
        {
            return Err(Error::InvalidArgument {
                context: "PagedKvCache::new",
                reason: "all PagedKvConfig dimensions must be >= 1".to_owned(),
            });
        }
        let kv_stride = config
            .num_kv_heads
            .checked_mul(config.head_dim)
            .ok_or(Error::ArithmeticOverflow {
                context: "PagedKvCache kv_stride",
            })?;
        let layer_stride = config
            .block_size
            .checked_mul(kv_stride)
            .ok_or(Error::ArithmeticOverflow {
                context: "PagedKvCache layer_stride",
            })?;
        let block_elems = config
            .num_layers
            .checked_mul(layer_stride)
            .ok_or(Error::ArithmeticOverflow {
                context: "PagedKvCache block_elems",
            })?;
        let pool_elems_per_side =
            config
                .num_blocks
                .checked_mul(block_elems)
                .ok_or(Error::ArithmeticOverflow {
                    context: "PagedKvCache pool_elems_per_side",
                })?;
        let total_kv_elems =
            pool_elems_per_side
                .checked_mul(2)
                .ok_or(Error::ArithmeticOverflow {
                    context: "PagedKvCache total_kv_elems",
                })?;

        let core_dtype = kv_dtype.as_core_dtype();
        let pool_bytes = limits.check_allocation(total_kv_elems, core_dtype)?;
        let block_bytes = block_elems
            .checked_mul(2 * core_dtype.size_in_bytes())
            .ok_or(Error::ArithmeticOverflow {
                context: "PagedKvCache block_bytes",
            })?;

        let block_ref_counts = vec![0usize; config.num_blocks];
        let block_hashes = vec![None; config.num_blocks];
        let arena = KvArena::new(kv_dtype, pool_elems_per_side);
        let free_list: Vec<usize> = (0..config.num_blocks).rev().collect();

        Ok(Self {
            config,
            kv_dtype,
            kv_stride,
            layer_stride,
            block_elems,
            block_bytes,
            pool_bytes,
            block_ref_counts,
            block_hashes,
            arena,
            free_list,
            evictable_lru: VecDeque::new(),
            prefix_cache: BTreeMap::new(),
            prefix_cache_hits: 0,
            sequences: BTreeMap::new(),
        })
    }

    /// Returns the pool configuration.
    pub const fn config(&self) -> PagedKvConfig {
        self.config
    }

    /// Returns the KV storage precision (`F32` or `F16`).
    pub const fn kv_dtype(&self) -> KvDType {
        self.kv_dtype
    }

    /// Returns the total pre-allocated K+V pool memory in bytes.
    pub const fn pool_bytes(&self) -> usize {
        self.pool_bytes
    }

    /// Returns `true` if at least `count` physical blocks are available (free or evictable APC).
    pub fn can_allocate_blocks(&self, count: usize) -> bool {
        self.free_list.len() + self.evictable_lru.len() >= count
    }

    /// Registers a new empty sequence `seq_id`.
    pub fn allocate_sequence(&mut self, seq_id: u64) -> Result<()> {
        if self.sequences.contains_key(&seq_id) {
            return Err(Error::InvalidArgument {
                context: "PagedKvCache::allocate_sequence",
                reason: format!("sequence {seq_id} already exists"),
            });
        }
        self.sequences.insert(
            seq_id,
            SequenceEntry {
                block_table: Vec::new(),
                seq_len: 0,
                layer_lens: vec![0; self.config.num_layers],
            },
        );
        Ok(())
    }

    /// Registers `seq_id` and automatically attaches any matching full prefix blocks from the
    /// **Automatic Prefix Cache (APC)** via chained FNV-1a token hashing.
    ///
    /// Leaves at least 1 trailing prompt token unmatched so the caller can always compute
    /// next-token logits via `forward_paged(&prompt[matched..], seq_id, cache)`.
    /// Returns the number of prompt tokens satisfied from the prefix cache (`matched`).
    pub fn allocate_sequence_with_prefix(
        &mut self,
        seq_id: u64,
        prompt_tokens: &[usize],
    ) -> Result<usize> {
        if self.sequences.contains_key(&seq_id) {
            return Err(Error::InvalidArgument {
                context: "PagedKvCache::allocate_sequence_with_prefix",
                reason: format!("sequence {seq_id} already exists"),
            });
        }

        let block_size = self.config.block_size;
        let max_cacheable = prompt_tokens.len().saturating_sub(1);
        let num_candidate_blocks = max_cacheable / block_size;

        let mut block_table = Vec::new();
        let mut matched_tokens = 0usize;
        let mut parent_hash = FNV1A_OFFSET_BASIS;

        for blk_idx in 0..num_candidate_blocks {
            let start = blk_idx * block_size;
            let Some(chunk) = prompt_tokens.get(start..start + block_size) else {
                break;
            };
            let h = hash_prefix_block(parent_hash, chunk);
            let Some(&phys_id) = self.prefix_cache.get(&h) else {
                break;
            };

            if self
                .block_ref_counts
                .get(phys_id)
                .is_some_and(|&rc| rc == 0)
            {
                self.evictable_lru.retain(|&id| id != phys_id);
            }
            if let Some(rc) = self.block_ref_counts.get_mut(phys_id) {
                *rc += 1;
            }
            block_table.push(phys_id);
            matched_tokens += block_size;
            self.prefix_cache_hits += 1;
            parent_hash = h;
        }

        self.sequences.insert(
            seq_id,
            SequenceEntry {
                block_table,
                seq_len: matched_tokens,
                layer_lens: vec![matched_tokens; self.config.num_layers],
            },
        );
        Ok(matched_tokens)
    }

    /// Indexes all completely populated full blocks of `seq_id` into the **Automatic Prefix Cache**
    /// using chained FNV-1a hashes of `tokens`.
    ///
    /// Returns the number of newly registered prefix blocks.
    pub fn register_prefix_blocks(&mut self, seq_id: u64, tokens: &[usize]) -> Result<usize> {
        let (block_table, min_layer_len) = {
            let entry = self
                .sequences
                .get(&seq_id)
                .ok_or_else(|| Error::InvalidArgument {
                    context: "PagedKvCache::register_prefix_blocks",
                    reason: format!("unknown sequence {seq_id}"),
                })?;
            let min_len = entry.layer_lens.iter().copied().min().unwrap_or(0);
            (entry.block_table.clone(), min_len)
        };

        let block_size = self.config.block_size;
        let full_blocks = min_layer_len.min(tokens.len()) / block_size;
        let mut parent_hash = FNV1A_OFFSET_BASIS;
        let mut registered = 0usize;

        for blk_idx in 0..full_blocks {
            let start = blk_idx * block_size;
            let Some(chunk) = tokens.get(start..start + block_size) else {
                break;
            };
            let Some(&phys_id) = block_table.get(blk_idx) else {
                break;
            };
            let h = hash_prefix_block(parent_hash, chunk);
            if !self.prefix_cache.contains_key(&h)
                && self.block_hashes.get(phys_id).is_some_and(Option::is_none)
            {
                self.prefix_cache.insert(h, phys_id);
                if let Some(slot) = self.block_hashes.get_mut(phys_id) {
                    *slot = Some(h);
                }
                registered += 1;
            }
            parent_hash = h;
        }
        Ok(registered)
    }

    /// Zero-copy forks `src_seq` into `dst_seq`, sharing all physical KV blocks via
    /// reference counting (Copy-on-Write prefix sharing).
    pub fn fork_sequence(&mut self, src_seq: u64, dst_seq: u64) -> Result<()> {
        if self.sequences.contains_key(&dst_seq) {
            return Err(Error::InvalidArgument {
                context: "PagedKvCache::fork_sequence",
                reason: format!("destination sequence {dst_seq} already exists"),
            });
        }
        let src = self
            .sequences
            .get(&src_seq)
            .cloned()
            .ok_or_else(|| Error::InvalidArgument {
                context: "PagedKvCache::fork_sequence",
                reason: format!("unknown source sequence {src_seq}"),
            })?;

        for &blk_id in &src.block_table {
            if let Some(rc) = self.block_ref_counts.get_mut(blk_id) {
                *rc += 1;
            }
        }
        self.sequences.insert(dst_seq, src);
        Ok(())
    }

    /// Frees `seq_id` and decrements reference counts on its physical blocks.
    ///
    /// Unreferenced blocks registered in the Automatic Prefix Cache move to the evictable LRU
    /// queue (retaining their KV data for future requests); uncached blocks return immediately
    /// to the free list.
    pub fn free_sequence(&mut self, seq_id: u64) -> Result<()> {
        let entry = self
            .sequences
            .remove(&seq_id)
            .ok_or_else(|| Error::InvalidArgument {
                context: "PagedKvCache::free_sequence",
                reason: format!("unknown sequence {seq_id}"),
            })?;
        for blk_id in entry.block_table {
            if let Some(rc) = self.block_ref_counts.get_mut(blk_id) {
                *rc = rc.saturating_sub(1);
                if *rc == 0 {
                    if self.block_hashes.get(blk_id).is_some_and(Option::is_some) {
                        self.evictable_lru.push_back(blk_id);
                    } else {
                        self.free_list.push(blk_id);
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns the number of cached tokens for `seq_id` at `layer`.
    pub fn seq_len(&self, seq_id: u64, layer: usize) -> Result<usize> {
        let entry = self
            .sequences
            .get(&seq_id)
            .ok_or_else(|| Error::InvalidArgument {
                context: "PagedKvCache::seq_len",
                reason: format!("unknown sequence {seq_id}"),
            })?;
        entry
            .layer_lens
            .get(layer)
            .copied()
            .ok_or(Error::IndexOutOfBounds {
                index: layer,
                len: self.config.num_layers,
            })
    }

    /// Appends one token's K and V vectors (each length `num_kv_heads * head_dim`) for `seq_id` at `layer`.
    ///
    /// Automatically allocates a new physical page when crossing a `block_size` boundary,
    /// and performs zero-allocation **Copy-on-Write** into a pre-allocated block if the target
    /// page is currently shared with another sequence.
    pub fn append_token_kv(
        &mut self,
        seq_id: u64,
        layer: usize,
        k_vec: &[f32],
        v_vec: &[f32],
    ) -> Result<()> {
        if layer >= self.config.num_layers {
            return Err(Error::IndexOutOfBounds {
                index: layer,
                len: self.config.num_layers,
            });
        }
        if k_vec.len() != self.kv_stride {
            return Err(Error::BufferLengthMismatch {
                expected: self.kv_stride,
                actual: k_vec.len(),
            });
        }
        if v_vec.len() != self.kv_stride {
            return Err(Error::BufferLengthMismatch {
                expected: self.kv_stride,
                actual: v_vec.len(),
            });
        }

        let pos = self.seq_len(seq_id, layer)?;
        let logical_block = pos / self.config.block_size;
        let offset_in_block = pos % self.config.block_size;

        // Ensure physical block exists for this logical block
        let need_new_block = self
            .sequences
            .get(&seq_id)
            .is_none_or(|e| logical_block >= e.block_table.len());

        if need_new_block {
            let new_blk_id = self.alloc_block()?;
            if let Some(entry) = self.sequences.get_mut(&seq_id) {
                entry.block_table.push(new_blk_id);
            }
        }

        // Copy-on-Write: if the target physical block is shared (ref_count > 1), copy in-place
        // into a freshly popped pre-allocated block with zero heap allocations.
        let current_blk_id = self
            .sequences
            .get(&seq_id)
            .and_then(|e| e.block_table.get(logical_block).copied())
            .ok_or(Error::InternalInvariant {
                message: "PagedKvCache missing logical block",
            })?;

        let target_blk_id = if self
            .block_ref_counts
            .get(current_blk_id)
            .is_some_and(|&rc| rc > 1)
        {
            let cloned_id = self.alloc_block()?;
            self.arena
                .copy_block(current_blk_id, cloned_id, self.block_elems)?;
            if let Some(rc) = self.block_ref_counts.get_mut(current_blk_id) {
                *rc = rc.saturating_sub(1);
            }
            if let Some(entry) = self.sequences.get_mut(&seq_id)
                && let Some(slot) = entry.block_table.get_mut(logical_block)
            {
                *slot = cloned_id;
            }
            cloned_id
        } else {
            // Invalidate APC entry if an exclusive block is ever mutated
            if let Some(Some(old_hash)) = self.block_hashes.get_mut(current_blk_id).map(Option::take)
            {
                self.prefix_cache.remove(&old_hash);
            }
            current_blk_id
        };

        let start = target_blk_id * self.block_elems
            + layer * self.layer_stride
            + offset_in_block * self.kv_stride;
        self.arena.write_token(start, k_vec, v_vec)?;

        if let Some(entry) = self.sequences.get_mut(&seq_id) {
            if let Some(l) = entry.layer_lens.get_mut(layer) {
                *l += 1;
            }
            entry.seq_len = entry.layer_lens.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }

    /// Computes exact **PagedAttention** for a single query head `q_head` (`len == head_dim`)
    /// attending over all cached tokens of `seq_id` at `(layer, kv_head)` across non-contiguous pages.
    pub fn paged_attention(
        &self,
        seq_id: u64,
        layer: usize,
        kv_head: usize,
        q_head: &[f32],
    ) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.config.head_dim];
        self.paged_attention_into(seq_id, layer, kv_head, q_head, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation, single-pass Online Softmax **PagedAttention** writing directly into `out`
    /// (`len == head_dim`).
    pub fn paged_attention_into(
        &self,
        seq_id: u64,
        layer: usize,
        kv_head: usize,
        q_head: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        self.validate_attention_args(layer, kv_head)?;
        if q_head.len() != self.config.head_dim {
            return Err(Error::BufferLengthMismatch {
                expected: self.config.head_dim,
                actual: q_head.len(),
            });
        }
        if out.len() != self.config.head_dim {
            return Err(Error::BufferLengthMismatch {
                expected: self.config.head_dim,
                actual: out.len(),
            });
        }

        let entry = self
            .sequences
            .get(&seq_id)
            .ok_or_else(|| Error::InvalidArgument {
                context: "PagedKvCache::paged_attention",
                reason: format!("unknown sequence {seq_id}"),
            })?;
        let seq_len = entry.layer_lens.get(layer).copied().unwrap_or(0);
        out.fill(0.0);
        if seq_len == 0 {
            return Ok(());
        }

        let head_dim = self.config.head_dim;
        let block_size = self.config.block_size;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let layer_head_off = layer * self.layer_stride + kv_head * head_dim;

        let mut max_score = f32::NEG_INFINITY;
        let mut sum_exp = 0.0f32;
        let mut remaining = seq_len;

        for &phys_id in &entry.block_table {
            if remaining == 0 {
                break;
            }
            let tokens_in_blk = remaining.min(block_size);
            let blk_base = phys_id
                .checked_mul(self.block_elems)
                .and_then(|b| b.checked_add(layer_head_off))
                .ok_or(Error::InternalInvariant {
                    message: "paged_attention physical block offset overflow",
                })?;

            for in_blk in 0..tokens_in_blk {
                let off = blk_base + in_blk * self.kv_stride;
                match &self.arena {
                    KvArena::F32 { k, v } => {
                        let k_slice =
                            k.get(off..off + head_dim)
                                .ok_or(Error::InternalInvariant {
                                    message: "paged_attention k slice bounds",
                                })?;
                        let v_slice =
                            v.get(off..off + head_dim)
                                .ok_or(Error::InternalInvariant {
                                    message: "paged_attention v slice bounds",
                                })?;
                        online_softmax_step_f32(
                            q_head,
                            k_slice,
                            v_slice,
                            scale,
                            &mut max_score,
                            &mut sum_exp,
                            out,
                        );
                    }
                    KvArena::F16 { k, v } => {
                        let k_slice =
                            k.get(off..off + head_dim)
                                .ok_or(Error::InternalInvariant {
                                    message: "paged_attention f16 k slice bounds",
                                })?;
                        let v_slice =
                            v.get(off..off + head_dim)
                                .ok_or(Error::InternalInvariant {
                                    message: "paged_attention f16 v slice bounds",
                                })?;
                        online_softmax_step_f16(
                            q_head,
                            k_slice,
                            v_slice,
                            scale,
                            &mut max_score,
                            &mut sum_exp,
                            out,
                        );
                    }
                }
            }

            remaining -= tokens_in_blk;
        }

        if remaining != 0 {
            return Err(Error::InternalInvariant {
                message: "paged_attention missing block",
            });
        }

        if sum_exp > 0.0 {
            let inv_sum = 1.0 / sum_exp;
            for o in out.iter_mut() {
                *o *= inv_sum;
            }
        }
        Ok(())
    }

    /// Grouped-Query Attention (GQA) single-pass **PagedAttention** over `group_size` query heads
    /// sharing the same `kv_head`.
    ///
    /// Both `q_group` and `out_group` have flat layout `[group_size * head_dim]`.
    pub fn paged_attention_gqa_into(
        &self,
        seq_id: u64,
        layer: usize,
        kv_head: usize,
        q_group: &[f32],
        out_group: &mut [f32],
    ) -> Result<()> {
        self.validate_attention_args(layer, kv_head)?;
        let head_dim = self.config.head_dim;
        if q_group.is_empty() || !q_group.len().is_multiple_of(head_dim) {
            return Err(Error::InvalidArgument {
                context: "PagedKvCache::paged_attention_gqa_into",
                reason: format!(
                    "q_group length {} must be a non-zero multiple of head_dim {}",
                    q_group.len(),
                    head_dim
                ),
            });
        }
        if out_group.len() != q_group.len() {
            return Err(Error::BufferLengthMismatch {
                expected: q_group.len(),
                actual: out_group.len(),
            });
        }

        let group_size = q_group.len() / head_dim;
        if group_size == 1 {
            return self.paged_attention_into(seq_id, layer, kv_head, q_group, out_group);
        }

        let entry = self
            .sequences
            .get(&seq_id)
            .ok_or_else(|| Error::InvalidArgument {
                context: "PagedKvCache::paged_attention_gqa_into",
                reason: format!("unknown sequence {seq_id}"),
            })?;
        let seq_len = entry.layer_lens.get(layer).copied().unwrap_or(0);
        out_group.fill(0.0);
        if seq_len == 0 {
            return Ok(());
        }

        let block_size = self.config.block_size;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let layer_head_off = layer * self.layer_stride + kv_head * head_dim;

        let mut stack_max = [f32::NEG_INFINITY; 16];
        let mut stack_sum = [0.0f32; 16];
        let mut heap_max = Vec::new();
        let mut heap_sum = Vec::new();
        let (max_scores, sum_exps): (&mut [f32], &mut [f32]) = if group_size <= 16 {
            (
                stack_max.get_mut(..group_size).unwrap_or(&mut []),
                stack_sum.get_mut(..group_size).unwrap_or(&mut []),
            )
        } else {
            heap_max.resize(group_size, f32::NEG_INFINITY);
            heap_sum.resize(group_size, 0.0f32);
            (&mut heap_max, &mut heap_sum)
        };

        let mut remaining = seq_len;
        for &phys_id in &entry.block_table {
            if remaining == 0 {
                break;
            }
            let tokens_in_blk = remaining.min(block_size);
            let blk_base = phys_id
                .checked_mul(self.block_elems)
                .and_then(|b| b.checked_add(layer_head_off))
                .ok_or(Error::InternalInvariant {
                    message: "paged_attention_gqa physical block offset overflow",
                })?;

            for in_blk in 0..tokens_in_blk {
                let off = blk_base + in_blk * self.kv_stride;
                for g in 0..group_size {
                    let q_off = g * head_dim;
                    let q_head =
                        q_group
                            .get(q_off..q_off + head_dim)
                            .ok_or(Error::InternalInvariant {
                                message: "paged_attention_gqa q slice bounds",
                            })?;
                    let out_head =
                        out_group
                            .get_mut(q_off..q_off + head_dim)
                            .ok_or(Error::InternalInvariant {
                                message: "paged_attention_gqa out slice bounds",
                            })?;
                    let m = max_scores.get_mut(g).ok_or(Error::InternalInvariant {
                        message: "paged_attention_gqa max_scores bounds",
                    })?;
                    let s = sum_exps.get_mut(g).ok_or(Error::InternalInvariant {
                        message: "paged_attention_gqa sum_exps bounds",
                    })?;

                    match &self.arena {
                        KvArena::F32 { k, v } => {
                            let k_slice =
                                k.get(off..off + head_dim)
                                    .ok_or(Error::InternalInvariant {
                                        message: "paged_attention_gqa k slice bounds",
                                    })?;
                            let v_slice =
                                v.get(off..off + head_dim)
                                    .ok_or(Error::InternalInvariant {
                                        message: "paged_attention_gqa v slice bounds",
                                    })?;
                            online_softmax_step_f32(q_head, k_slice, v_slice, scale, m, s, out_head);
                        }
                        KvArena::F16 { k, v } => {
                            let k_slice =
                                k.get(off..off + head_dim)
                                    .ok_or(Error::InternalInvariant {
                                        message: "paged_attention_gqa f16 k slice bounds",
                                    })?;
                            let v_slice =
                                v.get(off..off + head_dim)
                                    .ok_or(Error::InternalInvariant {
                                        message: "paged_attention_gqa f16 v slice bounds",
                                    })?;
                            online_softmax_step_f16(q_head, k_slice, v_slice, scale, m, s, out_head);
                        }
                    }
                }
            }

            remaining -= tokens_in_blk;
        }

        if remaining != 0 {
            return Err(Error::InternalInvariant {
                message: "paged_attention_gqa missing block",
            });
        }

        for (g, &sum_exp) in sum_exps.iter().enumerate() {
            if sum_exp > 0.0 {
                let inv_sum = 1.0 / sum_exp;
                let q_off = g * head_dim;
                if let Some(out_head) = out_group.get_mut(q_off..q_off + head_dim) {
                    for o in out_head.iter_mut() {
                        *o *= inv_sum;
                    }
                }
            }
        }
        Ok(())
    }

    /// Captures a [`PagedCacheStats`] snapshot.
    pub fn stats(&self) -> PagedCacheStats {
        let mut used_blocks = 0usize;
        let mut shared_blocks = 0usize;
        for &rc in &self.block_ref_counts {
            if rc > 0 {
                used_blocks += 1;
                if rc > 1 {
                    shared_blocks += 1;
                }
            }
        }
        PagedCacheStats {
            total_blocks: self.config.num_blocks,
            used_blocks,
            free_blocks: self.free_list.len() + self.evictable_lru.len(),
            shared_blocks,
            active_sequences: self.sequences.len(),
            cached_prefix_blocks: self.prefix_cache.len(),
            prefix_cache_hits: self.prefix_cache_hits,
        }
    }

    fn validate_attention_args(&self, layer: usize, kv_head: usize) -> Result<()> {
        if layer >= self.config.num_layers {
            return Err(Error::IndexOutOfBounds {
                index: layer,
                len: self.config.num_layers,
            });
        }
        if kv_head >= self.config.num_kv_heads {
            return Err(Error::IndexOutOfBounds {
                index: kv_head,
                len: self.config.num_kv_heads,
            });
        }
        Ok(())
    }

    fn alloc_block(&mut self) -> Result<usize> {
        let blk_id = if let Some(id) = self.free_list.pop() {
            id
        } else if let Some(victim_id) = self.evictable_lru.pop_front() {
            if let Some(Some(old_hash)) = self.block_hashes.get_mut(victim_id).map(Option::take) {
                self.prefix_cache.remove(&old_hash);
            }
            victim_id
        } else {
            return Err(Error::AllocationLimitExceeded {
                requested_bytes: self.pool_bytes.saturating_add(self.block_bytes),
                limit_bytes: self.pool_bytes,
            });
        };
        if let Some(rc) = self.block_ref_counts.get_mut(blk_id) {
            *rc = 1;
        }
        Ok(blk_id)
    }
}

fn hash_prefix_block(parent_hash: u64, tokens: &[usize]) -> u64 {
    let mut h = parent_hash;
    for &tok in tokens {
        for byte in (tok as u64).to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(FNV1A_PRIME);
        }
    }
    h
}

#[inline]
fn online_softmax_step_f32(
    q_head: &[f32],
    k_slice: &[f32],
    v_slice: &[f32],
    scale: f32,
    max_score: &mut f32,
    sum_exp: &mut f32,
    out: &mut [f32],
) {
    let mut dot = 0.0f32;
    for (&q, &k) in q_head.iter().zip(k_slice.iter()) {
        dot += q * k;
    }
    let score = dot * scale;

    if *max_score == f32::NEG_INFINITY {
        *max_score = score;
        *sum_exp = 1.0;
        out.copy_from_slice(v_slice);
    } else if score > *max_score {
        let rescale = (*max_score - score).exp();
        *sum_exp = *sum_exp * rescale + 1.0;
        for (o, &v) in out.iter_mut().zip(v_slice.iter()) {
            *o = *o * rescale + v;
        }
        *max_score = score;
    } else {
        let w = (score - *max_score).exp();
        *sum_exp += w;
        for (o, &v) in out.iter_mut().zip(v_slice.iter()) {
            *o += w * v;
        }
    }
}

#[inline]
fn online_softmax_step_f16(
    q_head: &[f32],
    k_slice: &[F16],
    v_slice: &[F16],
    scale: f32,
    max_score: &mut f32,
    sum_exp: &mut f32,
    out: &mut [f32],
) {
    let mut dot = 0.0f32;
    for (&q, &k) in q_head.iter().zip(k_slice.iter()) {
        dot += q * k.to_f32();
    }
    let score = dot * scale;

    if *max_score == f32::NEG_INFINITY {
        *max_score = score;
        *sum_exp = 1.0;
        for (o, &v) in out.iter_mut().zip(v_slice.iter()) {
            *o = v.to_f32();
        }
    } else if score > *max_score {
        let rescale = (*max_score - score).exp();
        *sum_exp = *sum_exp * rescale + 1.0;
        for (o, &v) in out.iter_mut().zip(v_slice.iter()) {
            *o = *o * rescale + v.to_f32();
        }
        *max_score = score;
    } else {
        let w = (score - *max_score).exp();
        *sum_exp += w;
        for (o, &v) in out.iter_mut().zip(v_slice.iter()) {
            *o += w * v.to_f32();
        }
    }
}

/// Copies one physical block to another distinct block inside a flat pool with zero heap allocation.
fn copy_block_in_pool<T: Copy>(
    pool: &mut [T],
    src_blk: usize,
    dst_blk: usize,
    block_elems: usize,
) -> Result<()> {
    if src_blk == dst_blk {
        return Ok(());
    }
    let src_start = src_blk
        .checked_mul(block_elems)
        .ok_or(Error::InternalInvariant {
            message: "CoW src block offset overflow",
        })?;
    let dst_start = dst_blk
        .checked_mul(block_elems)
        .ok_or(Error::InternalInvariant {
            message: "CoW dst block offset overflow",
        })?;
    let src_end = src_start
        .checked_add(block_elems)
        .ok_or(Error::InternalInvariant {
            message: "CoW src block end overflow",
        })?;
    let dst_end = dst_start
        .checked_add(block_elems)
        .ok_or(Error::InternalInvariant {
            message: "CoW dst block end overflow",
        })?;
    if src_end > pool.len() || dst_end > pool.len() {
        return Err(Error::InternalInvariant {
            message: "CoW block bounds out of range",
        });
    }

    if src_start < dst_start {
        let (left, right) = pool.split_at_mut(dst_start);
        let src_slice = left.get(src_start..src_end).ok_or(Error::InternalInvariant {
            message: "CoW src slice missing",
        })?;
        let dst_slice = right.get_mut(..block_elems).ok_or(Error::InternalInvariant {
            message: "CoW dst slice missing",
        })?;
        dst_slice.copy_from_slice(src_slice);
    } else {
        let (left, right) = pool.split_at_mut(src_start);
        let dst_slice = left
            .get_mut(dst_start..dst_end)
            .ok_or(Error::InternalInvariant {
                message: "CoW dst slice missing",
            })?;
        let src_slice = right.get(..block_elems).ok_or(Error::InternalInvariant {
            message: "CoW src slice missing",
        })?;
        dst_slice.copy_from_slice(src_slice);
    }
    Ok(())
}
