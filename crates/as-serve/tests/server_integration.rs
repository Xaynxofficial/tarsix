//! Integration tests for Phase 3 Inference Server (`as-serve`):
//! - Live TCP HTTP/1.1 requests to `/health`, `/v1/models`, `/v1/infer`, `/v1/chat/completions` (JSON + SSE), `/metrics`
//! - Concurrent requests coalesced through `DynamicBatcher`
//! - Graceful shutdown

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;

use as_backend::BinaryOp;
use as_core::{DType, Shape};
use as_graph::{Graph, Op};
use as_llm::{ByteTokenizer, KvDType, LlmConfig, LlmModel, SamplingConfig};
use as_runtime::{InferenceSession, RuntimeConfig};
use as_serve::{
    BatchConfig, ContinuousBatchConfig, InferenceServer, PagedEngineConfig, PagedLlmEngine,
    ServerConfig,
};

fn send_http(addr: SocketAddr, raw_req: &str) -> String {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(raw_req.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    resp
}

#[test]
fn inference_server_handles_health_infer_chat_sse_and_metrics() {
    let mut g = Graph::new();
    let x = g.add_input("x", Shape::new(vec![2]).unwrap(), DType::F32).unwrap();
    let c = g.add_constant(Shape::new(vec![2]).unwrap(), DType::F32, vec![10.0, 20.0]).unwrap();
    let out = g.add_op(Op::Binary(BinaryOp::Add), vec![x, c]).unwrap();
    g.mark_output(out).unwrap();

    let session = InferenceSession::new(g, RuntimeConfig::default()).unwrap();

    let cfg = ServerConfig {
        bind_addr: "127.0.0.1:0".to_owned(),
        batch_config: BatchConfig {
            max_batch_size: 4,
            max_wait_ms: 2,
            max_queue_depth: 32,
        },
        ..ServerConfig::default()
    };

    let mut server = InferenceServer::new(cfg);
    server.register_model("add-model", session).unwrap();
    server.with_chat_handler(Arc::new(|_model, prompt| {
        Ok(vec!["Echo: ".to_owned(), prompt.to_owned()])
    }));

    let handle = server.start().unwrap();
    let addr = handle.addr();

    // 1. GET /health
    let health = send_http(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(health.starts_with("HTTP/1.1 200 OK"));
    assert!(health.contains("\"status\":\"ok\""));

    // 2. GET /v1/models
    let models = send_http(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(models.contains("\"add-model\""));

    // 3. POST /v1/infer
    let infer_body = r#"{"model":"add-model","inputs":{"x":{"shape":[2],"values":[1.5,2.5]}}}"#;
    let infer_req = format!(
        "POST /v1/infer HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        infer_body.len(),
        infer_body
    );
    let infer_resp = send_http(addr, &infer_req);
    assert!(infer_resp.starts_with("HTTP/1.1 200 OK"), "resp={infer_resp}");
    assert!(infer_resp.contains("11.5"));
    assert!(infer_resp.contains("22.5"));

    // 4. POST /v1/chat/completions (SSE streaming)
    let chat_body = r#"{"model":"add-model","stream":true,"messages":[{"role":"user","content":"hello"}]}"#;
    let chat_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        chat_body.len(),
        chat_body
    );
    let chat_resp = send_http(addr, &chat_req);
    assert!(chat_resp.contains("text/event-stream"));
    assert!(chat_resp.contains("data: [DONE]"));
    assert!(chat_resp.contains("hello"));

    // 5. GET /metrics (Prometheus)
    let metrics = send_http(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(metrics.contains("tarsix_inferences_total 1"));
    assert!(metrics.contains("tarsix_chat_completions_total 1"));

    handle.shutdown();
}

#[test]
fn inference_server_serves_paged_llm_chat_json_sse_apc_and_kv_metrics() {
    let model = LlmModel::new(
        LlmConfig {
            vocab_size: 256,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 32,
            max_seq_len: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        31,
    )
    .unwrap();

    let engine = PagedLlmEngine::start(
        model,
        Arc::new(ByteTokenizer),
        PagedEngineConfig {
            block_size: 4,
            num_blocks: 16,
            kv_dtype: KvDType::F16,
            batch_config: ContinuousBatchConfig {
                max_running_seqs: 4,
                max_waiting_seqs: 16,
            },
            sampling: SamplingConfig {
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                repetition_penalty: 1.0,
            },
            seed: 42,
            eos_token_id: None,
            max_output_tokens: 16,
            max_prompt_tokens: 64,
        },
    )
    .unwrap();

    let mut server = InferenceServer::new(ServerConfig {
        bind_addr: "127.0.0.1:0".to_owned(),
        ..ServerConfig::default()
    });
    server.register_llm_model("tarsix-tiny", engine).unwrap();
    let handle = server.start().unwrap();
    let addr = handle.addr();

    // 1. /v1/models lists registered PagedLlmEngine
    let models = send_http(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(models.contains("\"tarsix-tiny\""));

    // 2. Non-streaming JSON /v1/chat/completions (populates 4-byte shared prefix "SYS:")
    let json_body = r#"{"model":"tarsix-tiny","max_tokens":3,"stream":false,"messages":[{"role":"user","content":"SYS:hello"}]}"#;
    let json_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        json_body.len(),
        json_body
    );
    let json_resp = send_http(addr, &json_req);
    assert!(json_resp.starts_with("HTTP/1.1 200 OK"), "resp={json_resp}");
    assert!(json_resp.contains("\"object\":\"chat.completion\""));
    assert!(json_resp.contains("\"finish_reason\":\"stop\""));

    // 3. Streaming SSE /v1/chat/completions sharing the same "SYS:" prefix -> hits APC!
    let sse_body = r#"{"model":"tarsix-tiny","max_tokens":3,"stream":true,"messages":[{"role":"user","content":"SYS:world"}]}"#;
    let sse_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        sse_body.len(),
        sse_body
    );
    let sse_resp = send_http(addr, &sse_req);
    assert!(sse_resp.contains("text/event-stream"), "resp={sse_resp}");
    assert!(sse_resp.contains("chat.completion.chunk"));
    assert!(sse_resp.contains("data: [DONE]"));

    // 4. Prometheus /metrics reports KV blocks, APC hits, and generated tokens
    let metrics = send_http(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(metrics.contains("tarsix_kv_blocks_total{model=\"tarsix-tiny\"} 16"));
    assert!(metrics.contains("tarsix_kv_blocks_used{model=\"tarsix-tiny\"} 0"));
    assert!(metrics.contains("tarsix_kv_prefix_cache_hits_total{model=\"tarsix-tiny\"} 1"));
    assert!(metrics.contains("tarsix_llm_tokens_generated_total{model=\"tarsix-tiny\"} 6"));

    handle.shutdown();
}

#[test]
fn server_reclaims_kv_blocks_on_sse_client_disconnect() {
    let model = LlmModel::new(
        LlmConfig {
            vocab_size: 256,
            hidden_size: 16,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 32,
            max_seq_len: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        71,
    )
    .unwrap();

    let engine = PagedLlmEngine::start(
        model,
        Arc::new(ByteTokenizer),
        PagedEngineConfig {
            block_size: 4,
            num_blocks: 16,
            kv_dtype: KvDType::F16,
            batch_config: ContinuousBatchConfig {
                max_running_seqs: 4,
                max_waiting_seqs: 16,
            },
            sampling: SamplingConfig {
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                repetition_penalty: 1.0,
            },
            seed: 9,
            eos_token_id: None,
            max_output_tokens: 64,
            max_prompt_tokens: 64,
        },
    )
    .unwrap();

    let mut server = InferenceServer::new(ServerConfig {
        bind_addr: "127.0.0.1:0".to_owned(),
        ..ServerConfig::default()
    });
    server.register_llm_model("disconnect-llm", engine).unwrap();
    let handle = server.start().unwrap();
    let addr = handle.addr();

    // Open SSE stream requesting 48 tokens, read just the first few bytes, then abruptly close TCP socket
    let body = r#"{"model":"disconnect-llm","max_tokens":48,"stream":true,"messages":[{"role":"user","content":"long stream"}]}"#;
    let raw_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.write_all(raw_req.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut first_buf = [0u8; 64];
        let _ = stream.read(&mut first_buf);
        // Socket drops here mid-stream!
    }

    // Give the background continuous batcher a brief moment to process cancellation & reclaim blocks
    let mut reclaimed = false;
    for _ in 0..40 {
        let metrics = send_http(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        if metrics.contains("tarsix_kv_blocks_used{model=\"disconnect-llm\"} 0") {
            reclaimed = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        reclaimed,
        "KV blocks were not reclaimed after abrupt SSE client disconnect"
    );

    handle.shutdown();
}

#[test]
fn server_handles_concurrent_load_and_malformed_inputs_without_leaks() {
    let mut model = LlmModel::new(
        LlmConfig {
            vocab_size: 256,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 64,
            max_seq_len: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        88,
    )
    .unwrap();
    model.quantize_q4().unwrap();

    let engine = PagedLlmEngine::start(
        model,
        Arc::new(ByteTokenizer),
        PagedEngineConfig {
            block_size: 4,
            num_blocks: 32,
            kv_dtype: KvDType::F16,
            batch_config: ContinuousBatchConfig {
                max_running_seqs: 8,
                max_waiting_seqs: 64,
            },
            sampling: SamplingConfig {
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                repetition_penalty: 1.0,
            },
            seed: 5,
            eos_token_id: None,
            max_output_tokens: 4,
            max_prompt_tokens: 32,
        },
    )
    .unwrap();

    let mut server = InferenceServer::new(ServerConfig {
        bind_addr: "127.0.0.1:0".to_owned(),
        max_concurrent_requests: 64,
        ..ServerConfig::default()
    });
    server.register_llm_model("stress-q4", engine).unwrap();
    let handle = server.start().unwrap();
    let addr = handle.addr();

    // Fire 24 concurrent requests: valid JSON, valid SSE, broken JSON, oversized prompt
    let mut workers = Vec::new();
    for i in 0..24usize {
        workers.push(std::thread::spawn(move || {
            let (body, expect_ok) = match i % 4 {
                0 => (
                    format!(
                        "{{\"model\":\"stress-q4\",\"max_tokens\":2,\"stream\":false,\"messages\":[{{\"role\":\"user\",\"content\":\"SYS:req{i}\"}}]}}"
                    ),
                    true,
                ),
                1 => (
                    format!(
                        "{{\"model\":\"stress-q4\",\"max_tokens\":2,\"stream\":true,\"messages\":[{{\"role\":\"user\",\"content\":\"SYS:sse{i}\"}}]}}"
                    ),
                    true,
                ),
                2 => ("{broken_json".to_owned(), false),
                _ => (
                    format!(
                        "{{\"model\":\"stress-q4\",\"max_tokens\":2,\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}",
                        "A".repeat(48) // exceeds max_prompt_tokens=32
                    ),
                    false,
                ),
            };
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let resp = send_http(addr, &req);
            if expect_ok {
                assert!(resp.starts_with("HTTP/1.1 200 OK"), "worker {i} failed: {resp}");
            } else {
                assert!(resp.starts_with("HTTP/1.1 400"), "worker {i} expected 400: {resp}");
            }
        }));
    }

    for w in workers {
        w.join().unwrap();
    }

    // All KV blocks must be cleanly reclaimed and server must remain healthy
    let metrics = send_http(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(metrics.contains("tarsix_kv_blocks_used{model=\"stress-q4\"} 0"));
    assert!(metrics.contains("tarsix_kv_blocks_free{model=\"stress-q4\"} 32"));

    handle.shutdown();
}
