export type DType = "f32" | "f64" | "f16" | "bf16" | "i32" | "i64";
export type Device = "cpu" | `metal:${number}` | `cuda:${number}` | `webgpu:${number}`;

export interface MemoryLimits {
  readonly maxTensorBytes: number;
  readonly maxRank: number;
}

export interface TensorHandle {
  readonly id: number;
  readonly shape: readonly number[];
  readonly dtype: DType;
  readonly device: Device;
}

export interface Q4LinearHandle {
  readonly id: number;
  readonly outFeatures: number;
  readonly inFeatures: number;
}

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

export declare class WasmEngineBridge implements NativeEngineBridge {
  static instantiate(wasmBytes: BufferSource): Promise<WasmEngineBridge>;
  zeros(shape: readonly number[], dtype?: DType, device?: Device): TensorHandle;
  ones(shape: readonly number[], dtype?: DType, device?: Device): TensorHandle;
  full(shape: readonly number[], value: number, dtype?: DType, device?: Device): TensorHandle;
  arange(start: number, end: number, step: number, device?: Device): TensorHandle;
  eye(n: number, dtype?: DType, device?: Device): TensorHandle;
  fromF32(data: Float32Array, shape: readonly number[], device?: Device): TensorHandle;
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
  rmsNorm(src: TensorHandle, weight: TensorHandle, eps?: number): TensorHandle;
  layerNorm(src: TensorHandle, weight: TensorHandle, bias?: TensorHandle | null, eps?: number): TensorHandle;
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

export declare class Tensor {
  static zeros(bridge: NativeEngineBridge, shape: readonly number[], dtype?: DType, device?: Device): Tensor;
  static ones(bridge: NativeEngineBridge, shape: readonly number[], dtype?: DType, device?: Device): Tensor;
  static full(bridge: NativeEngineBridge, shape: readonly number[], value: number, dtype?: DType, device?: Device): Tensor;
  static arange(bridge: NativeEngineBridge, start: number, end: number, step?: number, device?: Device): Tensor;
  static eye(bridge: NativeEngineBridge, n: number, dtype?: DType, device?: Device): Tensor;
  static fromF32(
    bridge: NativeEngineBridge,
    data: Float32Array | readonly number[],
    shape: readonly number[],
    device?: Device,
  ): Tensor;
  readonly shape: readonly number[];
  readonly rank: number;
  readonly numel: number;
  readonly dtype: DType;
  readonly device: Device;
  readonly handle: TensorHandle;
  add(other: Tensor): Tensor;
  sub(other: Tensor): Tensor;
  mul(other: Tensor): Tensor;
  div(other: Tensor): Tensor;
  matmul(other: Tensor): Tensor;
  neg(): Tensor;
  abs(): Tensor;
  exp(): Tensor;
  log(): Tensor;
  sqrt(): Tensor;
  pow(exponent: number): Tensor;
  relu(): Tensor;
  sigmoid(): Tensor;
  tanh(): Tensor;
  gelu(): Tensor;
  silu(): Tensor;
  softmax(axis?: number): Tensor;
  rmsNorm(weight: Tensor, eps?: number): Tensor;
  layerNorm(weight: Tensor, bias?: Tensor, eps?: number): Tensor;
  transpose(axisA: number, axisB: number): Tensor;
  reshape(newShape: readonly number[]): Tensor;
  unsqueeze(axis: number): Tensor;
  squeeze(axis: number): Tensor;
  contiguous(): Tensor;
  sum(axis?: number, keepdim?: boolean): Tensor;
  mean(axis?: number, keepdim?: boolean): Tensor;
  max(axis?: number, keepdim?: boolean): Tensor;
  min(axis?: number, keepdim?: boolean): Tensor;
  toF32Array(): Float32Array;
  dispose(): void;
}

export declare class Q4Linear {
  static fromWeight(bridge: NativeEngineBridge, weight: Tensor): Q4Linear;
  readonly outFeatures: number;
  readonly inFeatures: number;
  readonly storageBytes: number;
  readonly compressionRatio: number;
  forward(x: Tensor): Tensor;
  dispose(): void;
}

export declare function createEngine(customWasmBytes?: BufferSource): Promise<WasmEngineBridge>;
