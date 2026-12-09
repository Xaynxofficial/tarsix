/** Supported numeric tensor element data types matching Rust `as_core::DType`. */
export type DType = "f32" | "f64" | "f16" | "bf16" | "i32" | "i64";

/** Target execution device matching Rust `as_core::Device`. */
export type Device = "cpu" | `metal:${number}` | `cuda:${number}` | `webgpu:${number}`;

/** Security and resource limits enforced by the Rust core engine. */
export interface MemoryLimits {
  readonly maxTensorBytes: number;
  readonly maxRank: number;
}

/** Runtime session configuration matching Rust `as_runtime::RuntimeConfig`. */
export interface RuntimeConfig {
  readonly device?: Device;
  readonly limits?: MemoryLimits;
  readonly enableOptimization?: boolean;
  readonly enableProfiling?: boolean;
  readonly maxBatchSize?: number;
}

/** Autoregressive LLM sampling parameters matching Rust `as_llm::SamplingConfig`. */
export interface SamplingConfig {
  readonly temperature?: number;
  readonly topK?: number;
  readonly topP?: number;
  readonly repetitionPenalty?: number;
}

/** Execution telemetry returned by profiled inference runs. */
export interface InferenceProfile {
  readonly totalDurationUs: number;
  readonly executedNodes: number;
}

/** Opaque handle to a Rust-managed tensor buffer across N-API or WASM boundaries. */
export interface TensorHandle {
  readonly id: number;
  readonly shape: readonly number[];
  readonly dtype: DType;
  readonly device: Device;
}

/** Opaque handle to a 4-bit quantized linear layer (`Q4Linear`). */
export interface Q4LinearHandle {
  readonly id: number;
  readonly outFeatures: number;
  readonly inFeatures: number;
}

/**
 * Low-level bridge contract implemented by either:
 * - Node.js native N-API addon (`as-napi`)
 * - Browser / Node.js WebAssembly module (`as-wasm`)
 */
export interface NativeEngineBridge {
  zeros(shape: readonly number[], dtype: DType, device: Device): TensorHandle;
  ones(shape: readonly number[], dtype: DType, device: Device): TensorHandle;
  full(shape: readonly number[], value: number, dtype: DType, device: Device): TensorHandle;
  arange(start: number, end: number, step: number, device: Device): TensorHandle;
  eye(n: number, dtype: DType, device: Device): TensorHandle;
  fromF32(data: Float32Array, shape: readonly number[], device: Device): TensorHandle;
  toF32(handle: TensorHandle): Float32Array;
  add(lhs: TensorHandle, rhs: TensorHandle): TensorHandle;
  sub(lhs: TensorHandle, rhs: TensorHandle): TensorHandle;
  mul(lhs: TensorHandle, rhs: TensorHandle): TensorHandle;
  div(lhs: TensorHandle, rhs: TensorHandle): TensorHandle;
  matmul(lhs: TensorHandle, rhs: TensorHandle): TensorHandle;
  neg(src: TensorHandle): TensorHandle;
  abs(src: TensorHandle): TensorHandle;
  exp(src: TensorHandle): TensorHandle;
  log(src: TensorHandle): TensorHandle;
  sqrt(src: TensorHandle): TensorHandle;
  pow(src: TensorHandle, exponent: number): TensorHandle;
  relu(src: TensorHandle): TensorHandle;
  sigmoid(src: TensorHandle): TensorHandle;
  tanh(src: TensorHandle): TensorHandle;
  gelu(src: TensorHandle): TensorHandle;
  silu(src: TensorHandle): TensorHandle;
  softmax(src: TensorHandle, axis: number): TensorHandle;
  rmsNorm(src: TensorHandle, weight: TensorHandle, eps: number): TensorHandle;
  layerNorm(src: TensorHandle, weight: TensorHandle, bias: TensorHandle | null, eps: number): TensorHandle;
  transpose(src: TensorHandle, axisA: number, axisB: number): TensorHandle;
  reshape(src: TensorHandle, newShape: readonly number[]): TensorHandle;
  unsqueeze(src: TensorHandle, axis: number): TensorHandle;
  squeeze(src: TensorHandle, axis: number): TensorHandle;
  contiguous(src: TensorHandle): TensorHandle;
  sum(src: TensorHandle, axis?: number, keepdim?: boolean): TensorHandle;
  mean(src: TensorHandle, axis?: number, keepdim?: boolean): TensorHandle;
  max(src: TensorHandle, axis?: number, keepdim?: boolean): TensorHandle;
  min(src: TensorHandle, axis?: number, keepdim?: boolean): TensorHandle;
  dispose(handle: TensorHandle): void;
  q4FromWeight(weight: TensorHandle): Q4LinearHandle;
  q4Forward(layer: Q4LinearHandle, x: TensorHandle): TensorHandle;
  q4StorageBytes(layer: Q4LinearHandle): number;
  q4CompressionRatio(layer: Q4LinearHandle): number;
  q4Dispose(layer: Q4LinearHandle): void;
  liveTensorCount(): number;
}
