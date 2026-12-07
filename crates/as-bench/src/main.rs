//! Reproducible, zero-dependency benchmark runner for Milestone 1 CPU Tensor Engine.
//!
//! Run with: `cargo run --release -p as-bench`

use std::hint::black_box;
use std::time::{Duration, Instant};

use as_llm::{LlmConfig, LlmModel};
use as_tensor::{DType, Result, Tensor};

struct BenchStats {
    name: String,
    median_ms: f64,
    mean_ms: f64,
    p95_ms: f64,
    metric_label: String,
    metric_value: f64,
}

fn run_bench<F>(
    name: &str,
    warmup: usize,
    iters: usize,
    metric_label: &str,
    ops_per_iter: f64,
    mut f: F,
) -> Result<BenchStats>
where
    F: FnMut() -> Result<()>,
{
    for _ in 0..warmup {
        f()?;
    }

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        f()?;
        samples.push(start.elapsed());
    }

    samples.sort_unstable();
    let total_secs: f64 = samples.iter().map(Duration::as_secs_f64).sum();
    let mean_secs = total_secs / (iters.max(1) as f64);
    let median_secs = samples
        .get(iters / 2)
        .map_or(mean_secs, Duration::as_secs_f64);
    let p95_idx = ((iters * 95) / 100).min(iters.saturating_sub(1));
    let p95_secs = samples
        .get(p95_idx)
        .map_or(median_secs, Duration::as_secs_f64);

    let metric_value = if median_secs > 0.0 {
        ops_per_iter / median_secs
    } else {
        0.0
    };

    Ok(BenchStats {
        name: name.to_owned(),
        median_ms: median_secs * 1e3,
        mean_ms: mean_secs * 1e3,
        p95_ms: p95_secs * 1e3,
        metric_label: metric_label.to_owned(),
        metric_value,
    })
}

fn main() -> Result<()> {
    println!("=== Independent AI Computing Infrastructure — Milestone 1 CPU Benchmarks ===");
    println!(
        "Arch: {} | OS: {} | Build: {}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        if cfg!(debug_assertions) {
            "debug (WARNING: use --release)"
        } else {
            "release"
        }
    );
    println!(
        "{:<34} {:>10} {:>10} {:>10} {:>16}",
        "Benchmark", "Median(ms)", "Mean(ms)", "P95(ms)", "Throughput"
    );
    println!("{}", "-".repeat(84));

    let mut results = Vec::new();

    // 1. Element-wise contiguous add (1M f32 = 4 MB read + 4 MB read + 4 MB write = 12 MB)
    let n_elem = 1_000_000usize;
    let a_vec = Tensor::full(vec![n_elem], 1.25, DType::F32)?;
    let b_vec = Tensor::full(vec![n_elem], 2.75, DType::F32)?;
    let bytes_gb = (3.0 * (n_elem as f64) * 4.0) / 1e9;
    results.push(run_bench(
        "add_f32_contiguous_1M",
        5,
        25,
        "GB/s",
        bytes_gb,
        || {
            let out = black_box(&a_vec).add(black_box(&b_vec))?;
            black_box(out);
            Ok(())
        },
    )?);

    // 2. Broadcast add ([1024, 1024] + [1, 1024])
    let mat_1k = Tensor::full(vec![1024, 1024], 1.5, DType::F32)?;
    let bias_1k = Tensor::full(vec![1, 1024], 0.5, DType::F32)?;
    let bcast_gb = (2.0 * 1024.0 * 1024.0 * 4.0) / 1e9;
    results.push(run_bench(
        "add_f32_broadcast_1024x1024",
        3,
        15,
        "GB/s",
        bcast_gb,
        || {
            let out = black_box(&mat_1k).add(black_box(&bias_1k))?;
            black_box(out);
            Ok(())
        },
    )?);

    // 3. MatMul F32 256x256 (2 * N^3 FLOPs)
    let m256_a = Tensor::full(vec![256, 256], 0.5, DType::F32)?;
    let m256_b = Tensor::full(vec![256, 256], 0.25, DType::F32)?;
    let gflops_256 = (2.0 * 256.0 * 256.0 * 256.0) / 1e9;
    results.push(run_bench(
        "matmul_f32_256x256",
        3,
        15,
        "GFLOP/s",
        gflops_256,
        || {
            let out = black_box(&m256_a).matmul(black_box(&m256_b))?;
            black_box(out);
            Ok(())
        },
    )?);

    // 4. MatMul F32 512x512 (2 * N^3 FLOPs)
    let m512_a = Tensor::full(vec![512, 512], 0.5, DType::F32)?;
    let m512_b = Tensor::full(vec![512, 512], 0.25, DType::F32)?;
    let gflops_512 = (2.0 * 512.0 * 512.0 * 512.0) / 1e9;
    results.push(run_bench(
        "matmul_f32_512x512",
        2,
        7,
        "GFLOP/s",
        gflops_512,
        || {
            let out = black_box(&m512_a).matmul(black_box(&m512_b))?;
            black_box(out);
            Ok(())
        },
    )?);

    // 5. Reduction sum_axis on [1024, 1024]
    let red_gb = (1024.0 * 1024.0 * 4.0) / 1e9;
    results.push(run_bench(
        "sum_axis1_f32_1024x1024",
        3,
        15,
        "GB/s",
        red_gb,
        || {
            let out = black_box(&mat_1k).sum_axis(1, false)?;
            black_box(out);
            Ok(())
        },
    )?);

    for r in &results {
        println!(
            "{:<34} {:>10.3} {:>10.3} {:>10.3} {:>9.2} {}",
            r.name, r.median_ms, r.mean_ms, r.p95_ms, r.metric_value, r.metric_label
        );
    }

    run_llm_paged_benchmarks()?;
    Ok(())
}

fn run_llm_paged_benchmarks() -> Result<()> {
    println!();
    println!("=== LLM Inference Benchmarks (PagedKvCache + Q4Linear + Automatic Prefix Caching) ===");
    let cfg = LlmConfig {
        vocab_size: 1024,
        hidden_size: 256,
        num_layers: 4,
        num_heads: 8,
        num_kv_heads: 2, // 4:1 GQA
        intermediate_size: 512,
        max_seq_len: 256,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
    };

    let f32_model = LlmModel::new(cfg.clone(), 42)?;
    let mut q4_model = f32_model.clone();
    q4_model.quantize_q4()?;

    let f32_mb = (f32_model.weight_bytes() as f64) / (1024.0 * 1024.0);
    let q4_mb = (q4_model.weight_bytes() as f64) / (1024.0 * 1024.0);
    let f32_kv = f32_model.new_paged_kv_cache(16, 16)?;
    let f16_kv = q4_model.new_paged_kv_cache_f16(16, 16)?;

    println!(
        "Model weights:   FP32 {:.2} MiB -> Q4 {:.2} MiB ({:.2}x compression)",
        f32_mb,
        q4_mb,
        f32_mb / q4_mb.max(1e-6)
    );
    println!(
        "KV-Cache (256t): FP32 {:.2} KiB -> F16 {:.2} KiB (2.00x reduction)",
        (f32_kv.pool_bytes() as f64) / 1024.0,
        (f16_kv.pool_bytes() as f64) / 1024.0,
    );

    let prompt: Vec<usize> = (1..=36).collect(); // 32-token shared prefix (2 blocks) + 4 suffix tokens
    let decode_steps = 16usize;

    // 1. FP32 Dense + F32 PagedKV decode throughput
    let mut cache_f32 = f32_model.new_paged_kv_cache(16, 16)?;
    cache_f32.allocate_sequence(1)?;
    let t_prefill_f32 = Instant::now();
    let _ = black_box(f32_model.forward_paged(&prompt, 1, &mut cache_f32)?);
    let cold_ttft_f32_ms = t_prefill_f32.elapsed().as_secs_f64() * 1e3;

    let t_dec_f32 = Instant::now();
    for step in 0..decode_steps {
        let out = f32_model.forward_paged(&[(step % 64) + 1], 1, &mut cache_f32)?;
        black_box(out);
    }
    let dec_f32_tok_s = (decode_steps as f64) / t_dec_f32.elapsed().as_secs_f64().max(1e-9);

    // 2. Q4 + F16 PagedKV cold prefill, APC warm prefill, and decode throughput
    let mut cache_q4 = q4_model.new_paged_kv_cache_f16(16, 16)?;
    cache_q4.allocate_sequence_with_prefix(1, &prompt)?;
    let t_cold_q4 = Instant::now();
    let _ = black_box(q4_model.forward_paged(&prompt, 1, &mut cache_q4)?);
    let cold_ttft_q4_ms = t_cold_q4.elapsed().as_secs_f64() * 1e3;
    cache_q4.register_prefix_blocks(1, &prompt)?;

    let t_dec_q4 = Instant::now();
    for step in 0..decode_steps {
        let out = q4_model.forward_paged(&[(step % 64) + 1], 1, &mut cache_q4)?;
        black_box(out);
    }
    let dec_q4_tok_s = (decode_steps as f64) / t_dec_q4.elapsed().as_secs_f64().max(1e-9);
    cache_q4.free_sequence(1)?;

    // APC warm prefill: same 32-token system prompt + 4 different user tokens
    let mut prompt2: Vec<usize> = (1..=32).collect();
    prompt2.extend_from_slice(&[100, 101, 102, 103]);
    let matched = cache_q4.allocate_sequence_with_prefix(2, &prompt2)?;
    let t_warm_q4 = Instant::now();
    let _ = black_box(q4_model.forward_paged(
        prompt2.get(matched..).unwrap_or(&[]),
        2,
        &mut cache_q4,
    )?);
    let warm_ttft_q4_ms = t_warm_q4.elapsed().as_secs_f64() * 1e3;

    println!(
        "{:<34} {:>12} {:>16}",
        "LLM Scenario", "TTFT (ms)", "Decode / Speedup"
    );
    println!("{}", "-".repeat(66));
    println!(
        "{:<34} {:>12.2} {:>12.1} tok/s",
        "FP32 Dense + F32 PagedKV", cold_ttft_f32_ms, dec_f32_tok_s
    );
    println!(
        "{:<34} {:>12.2} {:>12.1} tok/s",
        "Q4Linear + F16 PagedKV (Cold)", cold_ttft_q4_ms, dec_q4_tok_s
    );
    println!(
        "{:<34} {:>12.2} {:>12.2}x TTFT",
        format!("Q4Linear + F16 + APC ({matched}/36 hit)"),
        warm_ttft_q4_ms,
        cold_ttft_q4_ms / warm_ttft_q4_ms.max(1e-6)
    );
    Ok(())
}
