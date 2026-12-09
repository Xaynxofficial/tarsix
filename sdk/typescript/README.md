# `tarsix`

Zero-dependency, memory-safe **Rust + WebAssembly** AI Tensor, Neural & 4-Bit Quantization Engine for **Node.js (>=18)** and **Web Browsers**.

- **54 kB gzipped (179 KiB raw)** self-contained WebAssembly binary bundled — no Rust toolchain, Python, or native build step required.
- Built on `#![forbid(unsafe_code)]` Rust core with overflow-checked shapes, NumPy-style broadcasting, batched N-D MatMul, zero-copy views, neural activations, Transformer norms, and **4-bit `Q4Linear` (~7.1x weight compression)**.
- Full TypeScript definitions (`index.d.ts`) included out of the box.

## Install

```bash
npm install tarsix
```

## Quick Start

### 1. Tensors, Activations & Transformer Norms

```ts
import { createEngine, Tensor } from "tarsix";

const engine = await createEngine();

const a = Tensor.fromF32(engine, [1, 2, 3, 4], [2, 2]);
const b = Tensor.fromF32(engine, [5, 6, 7, 8], [2, 2]);
const bias = Tensor.fromF32(engine, [1, -2], [1, 2]);

// Broadcast MatMul + Bias + Softmax
const logits = a.matmul(b).add(bias);
const probs = logits.softmax(-1);
console.log("probs:", probs.toF32Array());

// RMSNorm & SiLU (Llama / Transformer building blocks)
const gamma = Tensor.ones(engine, [2]);
const normed = logits.rmsNorm(gamma).silu();
console.log("normed:", normed.toF32Array());

for (const t of [a, b, bias, logits, probs, gamma, normed]) {
  t.dispose();
}
```

### 2. 4-Bit Quantized Linear (`Q4Linear`, ~7.1x Smaller Weights)

```ts
import { createEngine, Q4Linear, Tensor } from "tarsix";

const engine = await createEngine();

// Quantize a [outFeatures, inFeatures] FP32 weight matrix into 4-bit blocks
const weight = Tensor.fromF32(engine, new Float32Array(64 * 128).fill(0.25), [64, 128]);
const q4 = Q4Linear.fromWeight(engine, weight);
console.log(`Compressed: ${q4.storageBytes} bytes (${q4.compressionRatio.toFixed(2)}x smaller)`);

// Run quantized projection: x @ W_q^T
const x = Tensor.ones(engine, [2, 128]);
const y = q4.forward(x);
console.log("output shape:", y.shape); // [2, 64]

q4.dispose();
weight.dispose();
x.dispose();
y.dispose();
```

## API Overview (`v0.2.0`)

- **Constructors:** `Tensor.zeros`, `Tensor.ones`, `Tensor.full`, `Tensor.arange`, `Tensor.eye`, `Tensor.fromF32`
- **Binary & Matrix Ops:** `add`, `sub`, `mul`, `div`, `matmul` (2D & batched N-D, with authoritative broadcast shapes)
- **Element-Wise Math:** `neg`, `abs`, `exp`, `log`, `sqrt`, `pow`
- **Neural Activations & Norms:** `relu`, `sigmoid`, `tanh`, `gelu`, `silu`, `softmax(axis?)`, `rmsNorm(weight, eps?)`, `layerNorm(weight, bias?, eps?)`
- **Shape & View Ops:** `transpose`, `reshape`, `unsqueeze`, `squeeze`, `contiguous`
- **Reductions (Global & Axis-Aware):** `sum(axis?, keepdim?)`, `mean(axis?, keepdim?)`, `max(axis?, keepdim?)`, `min(axis?, keepdim?)`
- **4-Bit Quantization:** `Q4Linear.fromWeight`, `q4.forward(x)`, `q4.storageBytes`, `q4.compressionRatio`, `q4.dispose()`
- **Memory Introspection:** `tensor.shape`, `tensor.rank`, `tensor.numel`, `tensor.dispose()`, `engine.liveTensorCount()`

## Full Ecosystem

`tarsix` is the WebAssembly / TypeScript SDK of the [**Tarsix**](https://github.com/Xaynxofficial/tarsix) zero-dependency Rust AI computing infrastructure (CPU, Apple Silicon Metal GPU, CUDA, Graph Compiler, Autograd, LLM & Vision engines, Inference Server, Python & C/C++ bindings).

## License

Apache-2.0
