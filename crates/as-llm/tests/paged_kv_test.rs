//! Integration tests for Faz B `PagedKvCache` (PagedAttention + CoW prefix sharing).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use as_core::{Error, MemoryLimits};
use as_llm::{KvDType, LlmConfig, LlmModel, PagedKvCache, PagedKvConfig};

fn reference_attention(q: &[f32], ref_k: &[Vec<f32>], ref_v: &[Vec<f32>], kv_head: usize) -> Vec<f32> {
    let head_dim = q.len();
    let head_off = kv_head * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let scores: Vec<f32> = ref_k
        .iter()
        .map(|k| {
            q.iter()
                .zip(k[head_off..head_off + head_dim].iter())
                .map(|(a, b)| a * b)
                .sum::<f32>()
                * scale
        })
        .collect();
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut expected = vec![0.0f32; head_dim];
    for (t, &e) in exps.iter().enumerate() {
        let w = e / sum;
        for d in 0..head_dim {
            expected[d] += w * ref_v[t][head_off + d];
        }
    }
    expected
}

#[test]
fn paged_kv_cache_cow_prefix_sharing_and_exact_paged_attention() {
    let cfg = PagedKvConfig {
        num_layers: 2,
        num_kv_heads: 2,
        head_dim: 4,
        block_size: 4,
        num_blocks: 8,
    };
    let mut cache = PagedKvCache::new(cfg).unwrap();
    cache.allocate_sequence(1).unwrap();

    // Append a 4-token shared system prompt (fills exactly 1 physical block)
    let mut ref_k = Vec::new();
    let mut ref_v = Vec::new();
    for t in 0..4 {
        let k: Vec<f32> = (0..8).map(|i| ((t * 8 + i) as f32) * 0.1).collect();
        let v: Vec<f32> = (0..8).map(|i| ((t * 8 + i) as f32) * 0.05 + 1.0).collect();
        cache.append_token_kv(1, 0, &k, &v).unwrap();
        cache.append_token_kv(1, 1, &k, &v).unwrap();
        ref_k.push(k);
        ref_v.push(v);
    }
    assert_eq!(cache.stats().used_blocks, 1);
    assert_eq!(cache.stats().shared_blocks, 0);

    // Zero-copy fork sequence 1 -> sequence 2 (shared system prompt uses 0 extra blocks!)
    cache.fork_sequence(1, 2).unwrap();
    assert_eq!(cache.stats().used_blocks, 1);
    assert_eq!(cache.stats().shared_blocks, 1);

    // Sequence 2 diverges by appending token 5 (crosses block boundary -> allocates 1 new block, block 0 stays shared!)
    let k5 = vec![0.5f32; 8];
    let v5 = vec![2.0f32; 8];
    cache.append_token_kv(2, 0, &k5, &v5).unwrap();
    cache.append_token_kv(2, 1, &k5, &v5).unwrap();
    assert_eq!(cache.stats().used_blocks, 2);
    assert_eq!(cache.stats().shared_blocks, 1);

    // Verify PagedAttention on seq 1 matches exact contiguous attention
    let q = vec![0.2, -0.1, 0.4, 0.3];
    let paged_out = cache.paged_attention(1, 0, 0, &q).unwrap();

    let scale = 1.0 / (4.0f32).sqrt();
    let scores: Vec<f32> = ref_k
        .iter()
        .map(|k| {
            q.iter()
                .zip(k[0..4].iter())
                .map(|(a, b)| a * b)
                .sum::<f32>()
                * scale
        })
        .collect();
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut expected = vec![0.0f32; 4];
    for (t, &e) in exps.iter().enumerate() {
        let w = e / sum;
        for d in 0..4 {
            expected[d] += w * ref_v[t][d];
        }
    }
    for d in 0..4 {
        assert!((expected[d] - paged_out[d]).abs() < 1e-5);
    }

    // Freeing both sequences returns all blocks to the free list
    cache.free_sequence(1).unwrap();
    assert_eq!(cache.stats().used_blocks, 2); // seq 2 still holds block 0 & block 1
    assert_eq!(cache.stats().shared_blocks, 0);
    cache.free_sequence(2).unwrap();
    assert_eq!(cache.stats().used_blocks, 0);
    assert_eq!(cache.stats().free_blocks, 8);
}

#[test]
fn cow_on_partially_filled_shared_block_isolates_sequences() {
    let cfg = PagedKvConfig {
        num_layers: 2,
        num_kv_heads: 2,
        head_dim: 4,
        block_size: 4,
        num_blocks: 6,
    };
    let mut cache = PagedKvCache::new(cfg).unwrap();
    cache.allocate_sequence(1).unwrap();

    // Fill only 2 of 4 slots in block 0
    let mut seq1_k = Vec::new();
    let mut seq1_v = Vec::new();
    for t in 0..2 {
        let k: Vec<f32> = (0..8).map(|i| ((t * 8 + i) as f32) * 0.15 - 0.3).collect();
        let v: Vec<f32> = (0..8).map(|i| ((t * 8 + i) as f32) * 0.08 + 0.5).collect();
        cache.append_token_kv(1, 0, &k, &v).unwrap();
        cache.append_token_kv(1, 1, &k, &v).unwrap();
        seq1_k.push(k);
        seq1_v.push(v);
    }
    let mut seq2_k = seq1_k.clone();
    let mut seq2_v = seq1_v.clone();

    // Fork while block 0 is half-full -> block 0 is now shared (ref_count = 2)
    cache.fork_sequence(1, 2).unwrap();
    assert_eq!(cache.stats().used_blocks, 1);
    assert_eq!(cache.stats().shared_blocks, 1);

    // Append distinct token 2 to seq 2 inside the SAME logical block 0 -> MUST trigger CoW!
    let k2_seq2 = vec![1.2, -0.7, 0.4, 0.9, -0.2, 0.5, 0.1, -0.8];
    let v2_seq2 = vec![3.0, 2.0, 1.0, 4.0, -1.0, 0.5, 2.5, 1.5];
    cache.append_token_kv(2, 0, &k2_seq2, &v2_seq2).unwrap();
    cache.append_token_kv(2, 1, &k2_seq2, &v2_seq2).unwrap();
    seq2_k.push(k2_seq2);
    seq2_v.push(v2_seq2);

    // CoW cloned block 0 for seq 2: 2 used blocks, 0 shared blocks
    assert_eq!(cache.stats().used_blocks, 2);
    assert_eq!(cache.stats().shared_blocks, 0);

    // Append a completely different token 2 to seq 1 (no extra block needed, block 0 is exclusive now)
    let k2_seq1 = vec![-1.5, 0.8, -0.6, 0.2, 0.9, -0.4, 0.7, 0.3];
    let v2_seq1 = vec![-2.0, 5.0, -3.0, 0.5, 4.0, -2.5, 1.0, 6.0];
    cache.append_token_kv(1, 0, &k2_seq1, &v2_seq1).unwrap();
    cache.append_token_kv(1, 1, &k2_seq1, &v2_seq1).unwrap();
    seq1_k.push(k2_seq1);
    seq1_v.push(v2_seq1);
    assert_eq!(cache.stats().used_blocks, 2);

    // Verify zero cross-contamination between seq 1 and seq 2 on both layers and both heads
    let q = [0.3, -0.5, 0.7, 0.2];
    for layer in 0..2 {
        for kv_head in 0..2 {
            let exp1 = reference_attention(&q, &seq1_k, &seq1_v, kv_head);
            let exp2 = reference_attention(&q, &seq2_k, &seq2_v, kv_head);
            let got1 = cache.paged_attention(1, layer, kv_head, &q).unwrap();
            let got2 = cache.paged_attention(2, layer, kv_head, &q).unwrap();
            for d in 0..4 {
                assert!((exp1[d] - got1[d]).abs() < 1e-5);
                assert!((exp2[d] - got2[d]).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn multi_block_online_softmax_and_gqa_match_reference() {
    let cfg = PagedKvConfig {
        num_layers: 1,
        num_kv_heads: 2,
        head_dim: 4,
        block_size: 4,
        num_blocks: 8,
    };
    let mut cache = PagedKvCache::new(cfg).unwrap();
    cache.allocate_sequence(10).unwrap();
    cache.allocate_sequence(20).unwrap();

    // Interleave appends between seq 10 and seq 20 so physical blocks are non-contiguous
    let mut ref_k = Vec::new();
    let mut ref_v = Vec::new();
    for t in 0..11 {
        let k: Vec<f32> = (0..8)
            .map(|i| (((t * 7 + i * 3) as f32) * 0.13).sin())
            .collect();
        let v: Vec<f32> = (0..8)
            .map(|i| (((t * 5 + i * 2) as f32) * 0.11).cos() + 0.5)
            .collect();
        cache.append_token_kv(10, 0, &k, &v).unwrap();
        ref_k.push(k);
        ref_v.push(v);

        if t % 3 == 0 {
            let dummy = vec![0.1f32; 8];
            cache.append_token_kv(20, 0, &dummy, &dummy).unwrap();
        }
    }

    // 11 tokens with block_size=4 spans 3 non-contiguous physical blocks
    assert_eq!(cache.seq_len(10, 0).unwrap(), 11);

    // GQA: 4 query heads sharing kv_head = 1
    let q_heads: [[f32; 4]; 4] = [
        [0.4, -0.2, 0.8, 0.1],
        [-0.6, 0.5, 0.2, -0.9],
        [0.1, 0.9, -0.3, 0.7],
        [-0.2, -0.4, 0.6, 0.5],
    ];
    let q_group: Vec<f32> = q_heads.iter().flat_map(|h| h.iter().copied()).collect();
    let mut out_group = vec![999.0f32; q_group.len()];
    cache
        .paged_attention_gqa_into(10, 0, 1, &q_group, &mut out_group)
        .unwrap();

    for (g, q) in q_heads.iter().enumerate() {
        let expected = reference_attention(q, &ref_k, &ref_v, 1);
        let mut single_out = [0.0f32; 4];
        cache
            .paged_attention_into(10, 0, 1, q, &mut single_out)
            .unwrap();
        for d in 0..4 {
            assert!((expected[d] - single_out[d]).abs() < 1e-5);
            assert!((expected[d] - out_group[g * 4 + d]).abs() < 1e-5);
        }
    }
}

#[test]
fn enforces_memory_limits_and_reports_accurate_errors() {
    let cfg = PagedKvConfig {
        num_layers: 2,
        num_kv_heads: 2,
        head_dim: 4,
        block_size: 4,
        num_blocks: 2,
    };
    // Pool needs: 2 blocks * 2 layers * 4 tokens * 8 floats * 2 (K+V) * 4 bytes = 1024 bytes
    let too_small = MemoryLimits::new(512, 8);
    let err = PagedKvCache::with_limits(cfg, too_small).unwrap_err();
    assert_eq!(
        err,
        Error::AllocationLimitExceeded {
            requested_bytes: 1024,
            limit_bytes: 512,
        }
    );

    let mut cache = PagedKvCache::with_limits(cfg, MemoryLimits::new(1024, 8)).unwrap();
    assert_eq!(cache.pool_bytes(), 1024);
    assert!(cache.can_allocate_blocks(2));
    assert!(!cache.can_allocate_blocks(3));
    cache.allocate_sequence(1).unwrap();

    // v_vec mismatch must report v_vec.len(), not k_vec.len()
    let k_ok = vec![0.0f32; 8];
    let v_bad = vec![0.0f32; 5];
    assert_eq!(
        cache.append_token_kv(1, 0, &k_ok, &v_bad).unwrap_err(),
        Error::BufferLengthMismatch {
            expected: 8,
            actual: 5,
        }
    );

    // Exhaust all 2 blocks (8 tokens on layer 0), then 9th token must return byte-accurate OOM
    for _ in 0..8 {
        cache.append_token_kv(1, 0, &k_ok, &k_ok).unwrap();
    }
    assert!(!cache.can_allocate_blocks(1));
    assert_eq!(
        cache.append_token_kv(1, 0, &k_ok, &k_ok).unwrap_err(),
        Error::AllocationLimitExceeded {
            requested_bytes: 1536,
            limit_bytes: 1024,
        }
    );
}

#[test]
fn llm_forward_paged_matches_standard_forward_and_supports_cow_fork() {
    let model = LlmModel::new(
        LlmConfig {
            vocab_size: 32,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2, // GQA 2:1
            intermediate_size: 64,
            max_seq_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        42,
    )
    .unwrap();

    // 1. Compare full standard forward vs. paged prefill + multi-block incremental decode
    let tokens = [1usize, 5, 9, 2, 7, 3];
    let full_logits = model.forward(&tokens, None).unwrap().to_f32_vec().unwrap();

    let mut cache = model.new_paged_kv_cache(4, 8).unwrap();
    cache.allocate_sequence(1).unwrap();

    let prefill_logits = model
        .forward_paged(&tokens[..4], 1, &mut cache)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let step4_logits = model
        .forward_paged(&[tokens[4]], 1, &mut cache)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let step5_logits = model
        .forward_paged(&[tokens[5]], 1, &mut cache)
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let vocab = 32usize;
    for (a, b) in prefill_logits.iter().zip(full_logits[..4 * vocab].iter()) {
        assert!((a - b).abs() < 1e-4, "prefill mismatch: {a} vs {b}");
    }
    for (a, b) in step4_logits
        .iter()
        .zip(full_logits[4 * vocab..5 * vocab].iter())
    {
        assert!((a - b).abs() < 1e-4, "decode step 4 mismatch: {a} vs {b}");
    }
    for (a, b) in step5_logits
        .iter()
        .zip(full_logits[5 * vocab..6 * vocab].iter())
    {
        assert!((a - b).abs() < 1e-4, "decode step 5 mismatch: {a} vs {b}");
    }

    // 2. Prefix sharing + CoW fork on a partially-filled block (3 of 4 slots)
    cache.allocate_sequence(10).unwrap();
    let shared_prompt = [2usize, 6, 11];
    model.forward_paged(&shared_prompt, 10, &mut cache).unwrap();
    cache.fork_sequence(10, 20).unwrap();
    assert_eq!(cache.stats().shared_blocks, 1);

    // Diverge seq 10 and seq 20 inside the same block -> triggers CoW
    let seq10_next = model.forward_paged(&[4], 10, &mut cache).unwrap().to_f32_vec().unwrap();
    let seq20_next = model.forward_paged(&[15], 20, &mut cache).unwrap().to_f32_vec().unwrap();
    assert_eq!(cache.stats().shared_blocks, 0);

    let ref10 = model.forward(&[2, 6, 11, 4], None).unwrap().to_f32_vec().unwrap();
    let ref20 = model.forward(&[2, 6, 11, 15], None).unwrap().to_f32_vec().unwrap();
    for (a, b) in seq10_next.iter().zip(ref10[3 * vocab..4 * vocab].iter()) {
        assert!((a - b).abs() < 1e-4, "fork seq10 mismatch: {a} vs {b}");
    }
    for (a, b) in seq20_next.iter().zip(ref20[3 * vocab..4 * vocab].iter()) {
        assert!((a - b).abs() < 1e-4, "fork seq20 mismatch: {a} vs {b}");
    }
}

#[test]
fn f16_paged_kv_cache_halves_memory_and_matches_f32_forward() {
    let model = LlmModel::new(
        LlmConfig {
            vocab_size: 32,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 64,
            max_seq_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        99,
    )
    .unwrap();

    let f32_cache = model.new_paged_kv_cache(4, 6).unwrap();
    let mut f16_cache = model.new_paged_kv_cache_f16(4, 6).unwrap();
    assert_eq!(f16_cache.kv_dtype(), KvDType::F16);
    assert_eq!(f16_cache.pool_bytes() * 2, f32_cache.pool_bytes());

    let tokens = [3usize, 7, 1, 14, 9, 2];
    let ref_logits = model.forward(&tokens, None).unwrap().to_f32_vec().unwrap();

    f16_cache.allocate_sequence(1).unwrap();
    model.forward_paged(&tokens[..5], 1, &mut f16_cache).unwrap();
    let last_f16 = model
        .forward_paged(&[tokens[5]], 1, &mut f16_cache)
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let vocab = 32;
    for (a, b) in last_f16.iter().zip(ref_logits[5 * vocab..6 * vocab].iter()) {
        assert!((a - b).abs() < 5e-3, "f16 paged mismatch: {a} vs {b}");
    }
}

#[test]
fn automatic_prefix_caching_reuses_blocks_and_evicts_lru() {
    let model = LlmModel::new(
        LlmConfig {
            vocab_size: 32,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 64,
            max_seq_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        55,
    )
    .unwrap();

    // 2 total blocks of size 4
    let mut cache = model.new_paged_kv_cache(4, 2).unwrap();

    // Request 1 prefills 5 tokens (block 0 = [1, 2, 3, 4], block 1 = [5]) and registers block 0
    let prompt1 = [1usize, 2, 3, 4, 5];
    assert_eq!(cache.allocate_sequence_with_prefix(1, &prompt1).unwrap(), 0);
    model.forward_paged(&prompt1, 1, &mut cache).unwrap();
    assert_eq!(cache.register_prefix_blocks(1, &prompt1).unwrap(), 1);
    cache.free_sequence(1).unwrap();

    // Block 0 is now idle in the LRU prefix cache (evictable, so free_blocks == 2)
    let st = cache.stats();
    assert_eq!(st.used_blocks, 0);
    assert_eq!(st.free_blocks, 2);
    assert_eq!(st.cached_prefix_blocks, 1);

    // Request 2 shares the 4-token system prompt [1, 2, 3, 4] and diverges on token 9
    let prompt2 = [1usize, 2, 3, 4, 9];
    let matched = cache.allocate_sequence_with_prefix(2, &prompt2).unwrap();
    assert_eq!(matched, 4);
    assert_eq!(cache.stats().prefix_cache_hits, 1);

    // Only prefill the 1 uncached suffix token [9]!
    let logits_apc = model
        .forward_paged(&prompt2[matched..], 2, &mut cache)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let ref_logits = model.forward(&prompt2, None).unwrap().to_f32_vec().unwrap();
    let vocab = 32;
    for (a, b) in logits_apc.iter().zip(ref_logits[4 * vocab..5 * vocab].iter()) {
        assert!((a - b).abs() < 1e-4, "APC logits mismatch: {a} vs {b}");
    }
    cache.free_sequence(2).unwrap();

    // Now allocate a completely unrelated 8-token sequence (needs all 2 blocks) -> must LRU-evict cached block 0!
    let unrelated = [20usize, 21, 22, 23, 24, 25, 26, 27];
    assert_eq!(cache.allocate_sequence_with_prefix(3, &unrelated).unwrap(), 0);
    model.forward_paged(&unrelated, 3, &mut cache).unwrap();
    assert_eq!(cache.stats().used_blocks, 2);
    assert_eq!(cache.stats().cached_prefix_blocks, 0);
}

#[test]
fn q4_quantized_llm_with_f16_paged_kv_compresses_and_matches_q4_forward() {
    let mut model = LlmModel::new(
        LlmConfig {
            vocab_size: 32,
            hidden_size: 64, // multiple of Q4_BLOCK_SIZE (32) -> exercises fused Q4 fast path
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            max_seq_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        101,
    )
    .unwrap();

    let dense_bytes = model.weight_bytes();
    assert!(!model.is_quantized_q4());
    model.quantize_q4().unwrap();
    assert!(model.is_quantized_q4());
    let q4_bytes = model.weight_bytes();
    assert!(
        q4_bytes * 4 < dense_bytes,
        "expected >4x overall compression, got {dense_bytes} -> {q4_bytes}"
    );

    let tokens = [2usize, 8, 15, 4, 11, 6];
    let full_q4 = model.forward(&tokens, None).unwrap().to_f32_vec().unwrap();

    let mut f16_cache = model.new_paged_kv_cache_f16(4, 6).unwrap();
    f16_cache.allocate_sequence(1).unwrap();
    model.forward_paged(&tokens[..5], 1, &mut f16_cache).unwrap();
    let step5_q4_f16 = model
        .forward_paged(&[tokens[5]], 1, &mut f16_cache)
        .unwrap()
        .to_f32_vec()
        .unwrap();

    let vocab = 32;
    for (a, b) in step5_q4_f16.iter().zip(full_q4[5 * vocab..6 * vocab].iter()) {
        assert!((a - b).abs() < 5e-3, "Q4+F16 paged mismatch: {a} vs {b}");
    }
}
