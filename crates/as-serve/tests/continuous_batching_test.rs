//! Integration tests for Faz B `ContinuousBatcher` (vLLM-style iteration-level batching).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use as_core::Result;
use as_llm::{LlmConfig, LlmModel, SamplingConfig};
use as_serve::{
    ActiveSequence, ContinuousBatchConfig, ContinuousBatcher, PagedLlmGenerator, SequenceRequest,
    StepGenerator,
};

struct DeterministicGenerator;

impl StepGenerator for DeterministicGenerator {
    fn step_batch(&mut self, active: &[ActiveSequence]) -> Result<Vec<usize>> {
        // Emit next token = last_token + 1
        Ok(active
            .iter()
            .map(|s| s.tokens.last().copied().unwrap_or(0) + 1)
            .collect())
    }
}

#[test]
fn continuous_batcher_admits_waiting_seq_immediately_when_short_seq_finishes() {
    let mut batcher = ContinuousBatcher::new(ContinuousBatchConfig {
        max_running_seqs: 2,
        max_waiting_seqs: 16,
    })
    .unwrap();

    // Seq 1: short (2 tokens), Seq 2: long (5 tokens), Seq 3: waiting (2 tokens)
    batcher
        .submit(SequenceRequest {
            seq_id: 1,
            prompt_tokens: vec![10],
            max_new_tokens: 2,
            eos_token_id: None,
        })
        .unwrap();
    batcher
        .submit(SequenceRequest {
            seq_id: 2,
            prompt_tokens: vec![20],
            max_new_tokens: 5,
            eos_token_id: None,
        })
        .unwrap();
    batcher
        .submit(SequenceRequest {
            seq_id: 3,
            prompt_tokens: vec![30],
            max_new_tokens: 2,
            eos_token_id: None,
        })
        .unwrap();

    let mut generator = DeterministicGenerator;
    let events = batcher.run_until_empty(&mut generator).unwrap();

    // Seq 1 finishes at iteration 1; Seq 3 MUST start at iteration 2 (while Seq 2 is still running!)
    // Total iterations = max(5, 2+2) = 5 instead of static batching's 5 + 2 = 7!
    let stats = batcher.stats();
    assert_eq!(stats.iterations, 5);
    assert_eq!(stats.completed_sequences, 3);
    assert_eq!(stats.tokens_generated, 9);
    assert_eq!(stats.peak_running_seqs, 2);

    let seq3_first_iter = events
        .iter()
        .find(|e| e.seq_id == 3)
        .map(|e| e.iteration)
        .unwrap();
    assert_eq!(seq3_first_iter, 2, "seq 3 must be admitted immediately on iteration 2");
    assert_eq!(batcher.completed()[&1], vec![11, 12]);
    assert_eq!(batcher.completed()[&2], vec![21, 22, 23, 24, 25]);
    assert_eq!(batcher.completed()[&3], vec![31, 32]);
}

#[test]
fn continuous_batcher_with_paged_llm_generator_enforces_kv_block_admission_and_frees_blocks() {
    let model = LlmModel::new(
        LlmConfig {
            vocab_size: 24,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 32,
            max_seq_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        7,
    )
    .unwrap();

    // Pool has only 4 blocks (block_size = 4). Each 6-token sequence (3 prompt + 3 new) needs 2 blocks,
    // so at most 2 sequences can run concurrently even when max_running_seqs = 4.
    let cache = model.new_paged_kv_cache(4, 4).unwrap();
    let sampling = SamplingConfig {
        temperature: 0.0, // greedy deterministic
        top_k: 1,
        top_p: 1.0,
        repetition_penalty: 1.0,
    };
    let mut generator = PagedLlmGenerator::new(&model, cache, sampling, 123);

    let mut batcher = ContinuousBatcher::new(ContinuousBatchConfig {
        max_running_seqs: 4,
        max_waiting_seqs: 16,
    })
    .unwrap();

    for (seq_id, prompt) in [(1, vec![1, 2, 3]), (2, vec![4, 5, 6]), (3, vec![7, 8, 9])] {
        batcher
            .submit(SequenceRequest {
                seq_id,
                prompt_tokens: prompt,
                max_new_tokens: 3,
                eos_token_id: None,
            })
            .unwrap();
    }

    batcher.run_until_empty(&mut generator).unwrap();

    let stats = batcher.stats();
    assert_eq!(stats.completed_sequences, 3);
    assert_eq!(stats.tokens_generated, 9);
    // KV block admission control must cap concurrency to 2 (4 blocks / 2 blocks per seq)
    assert_eq!(stats.peak_running_seqs, 2);

    // All KV blocks must be cleanly reclaimed on completion
    let kv_stats = generator.cache_stats();
    assert_eq!(kv_stats.used_blocks, 0);
    assert_eq!(kv_stats.free_blocks, 4);
    assert_eq!(kv_stats.active_sequences, 0);

    // Verify greedy output of seq 1 matches standalone LlmModel::forward
    let mut expected_history = vec![1usize, 2, 3];
    for step in 0..3 {
        let logits = model.forward(&expected_history, None).unwrap().to_f32_vec().unwrap();
        let vocab = 24;
        let last = &logits[(expected_history.len() - 1) * vocab..expected_history.len() * vocab];
        let best_tok = last
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(batcher.completed()[&1][step], best_tok);
        expected_history.push(best_tok);
    }
}

#[test]
fn paged_llm_generator_automatic_prefix_caching_reuses_shared_system_prompt() {
    let model = LlmModel::new(
        LlmConfig {
            vocab_size: 24,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 32,
            max_seq_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        19,
    )
    .unwrap();

    let cache = model.new_paged_kv_cache_f16(4, 8).unwrap();
    let sampling = SamplingConfig {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        repetition_penalty: 1.0,
    };
    let mut generator = PagedLlmGenerator::new(&model, cache, sampling, 77);
    let mut batcher = ContinuousBatcher::new(ContinuousBatchConfig {
        max_running_seqs: 2,
        max_waiting_seqs: 8,
    })
    .unwrap();

    // First request populates and caches the 4-token system prompt [1, 2, 3, 4]
    batcher
        .submit(SequenceRequest {
            seq_id: 1,
            prompt_tokens: vec![1, 2, 3, 4, 5],
            max_new_tokens: 2,
            eos_token_id: None,
        })
        .unwrap();
    batcher.run_until_empty(&mut generator).unwrap();
    assert_eq!(generator.cache_stats().cached_prefix_blocks, 1);

    // Second independent request shares [1, 2, 3, 4] and must hit APC automatically
    batcher
        .submit(SequenceRequest {
            seq_id: 2,
            prompt_tokens: vec![1, 2, 3, 4, 10],
            max_new_tokens: 2,
            eos_token_id: None,
        })
        .unwrap();
    batcher.run_until_empty(&mut generator).unwrap();
    assert!(generator.cache_stats().prefix_cache_hits >= 1);
    assert_eq!(batcher.completed()[&2].len(), 2);
}
