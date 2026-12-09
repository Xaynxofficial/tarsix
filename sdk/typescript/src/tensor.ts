import type { Device, DType, NativeEngineBridge, Q4LinearHandle, TensorHandle } from "./types.js";

/**
 * Strongly typed N-dimensional Tensor backed by the Rust core engine
 * over WebAssembly (Node.js & Browsers).
 */
export class Tensor {
  readonly #bridge: NativeEngineBridge;
  readonly #handle: TensorHandle;
  #disposed = false;

  private constructor(bridge: NativeEngineBridge, handle: TensorHandle) {
    this.#bridge = bridge;
    this.#handle = handle;
  }

  /** @internal */
  static fromHandle(bridge: NativeEngineBridge, handle: TensorHandle): Tensor {
    return new Tensor(bridge, handle);
  }

  static zeros(
    bridge: NativeEngineBridge,
    shape: readonly number[],
    dtype: DType = "f32",
    device: Device = "cpu",
  ): Tensor {
    return new Tensor(bridge, bridge.zeros(shape, dtype, device));
  }

  static ones(
    bridge: NativeEngineBridge,
    shape: readonly number[],
    dtype: DType = "f32",
    device: Device = "cpu",
  ): Tensor {
    return new Tensor(bridge, bridge.ones(shape, dtype, device));
  }

  static full(
    bridge: NativeEngineBridge,
    shape: readonly number[],
    value: number,
    dtype: DType = "f32",
    device: Device = "cpu",
  ): Tensor {
    return new Tensor(bridge, bridge.full(shape, value, dtype, device));
  }

  static arange(
    bridge: NativeEngineBridge,
    start: number,
    end: number,
    step = 1,
    device: Device = "cpu",
  ): Tensor {
    return new Tensor(bridge, bridge.arange(start, end, step, device));
  }

  static eye(
    bridge: NativeEngineBridge,
    n: number,
    dtype: DType = "f32",
    device: Device = "cpu",
  ): Tensor {
    return new Tensor(bridge, bridge.eye(n, dtype, device));
  }

  static fromF32(
    bridge: NativeEngineBridge,
    data: Float32Array | readonly number[],
    shape: readonly number[],
    device: Device = "cpu",
  ): Tensor {
    const arr = data instanceof Float32Array ? data : new Float32Array(data);
    return new Tensor(bridge, bridge.fromF32(arr, shape, device));
  }

  get shape(): readonly number[] {
    return this.#handle.shape;
  }

  get rank(): number {
    return this.#handle.shape.length;
  }

  get numel(): number {
    return this.#handle.shape.reduce((acc, d) => acc * d, 1);
  }

  get dtype(): DType {
    return this.#handle.dtype;
  }

  get device(): Device {
    return this.#handle.device;
  }

  get handle(): TensorHandle {
    this.#assertAlive();
    return this.#handle;
  }

  add(other: Tensor): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.add(this.#handle, other.handle));
  }

  sub(other: Tensor): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.sub(this.#handle, other.handle));
  }

  mul(other: Tensor): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.mul(this.#handle, other.handle));
  }

  div(other: Tensor): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.div(this.#handle, other.handle));
  }

  matmul(other: Tensor): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.matmul(this.#handle, other.handle));
  }

  neg(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.neg(this.#handle));
  }

  abs(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.abs(this.#handle));
  }

  exp(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.exp(this.#handle));
  }

  log(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.log(this.#handle));
  }

  sqrt(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.sqrt(this.#handle));
  }

  pow(exponent: number): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.pow(this.#handle, exponent));
  }

  relu(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.relu(this.#handle));
  }

  sigmoid(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.sigmoid(this.#handle));
  }

  tanh(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.tanh(this.#handle));
  }

  gelu(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.gelu(this.#handle));
  }

  silu(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.silu(this.#handle));
  }

  softmax(axis = -1): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.softmax(this.#handle, axis));
  }

  rmsNorm(weight: Tensor, eps = 1e-5): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.rmsNorm(this.#handle, weight.handle, eps));
  }

  layerNorm(weight: Tensor, bias?: Tensor, eps = 1e-5): Tensor {
    this.#assertAlive();
    return new Tensor(
      this.#bridge,
      this.#bridge.layerNorm(this.#handle, weight.handle, bias ? bias.handle : null, eps),
    );
  }

  transpose(axisA: number, axisB: number): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.transpose(this.#handle, axisA, axisB));
  }

  reshape(newShape: readonly number[]): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.reshape(this.#handle, newShape));
  }

  unsqueeze(axis: number): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.unsqueeze(this.#handle, axis));
  }

  squeeze(axis: number): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.squeeze(this.#handle, axis));
  }

  contiguous(): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.contiguous(this.#handle));
  }

  sum(axis?: number, keepdim = false): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.sum(this.#handle, axis, keepdim));
  }

  mean(axis?: number, keepdim = false): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.mean(this.#handle, axis, keepdim));
  }

  max(axis?: number, keepdim = false): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.max(this.#handle, axis, keepdim));
  }

  min(axis?: number, keepdim = false): Tensor {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.min(this.#handle, axis, keepdim));
  }

  toF32Array(): Float32Array {
    this.#assertAlive();
    return this.#bridge.toF32(this.#handle);
  }

  dispose(): void {
    if (!this.#disposed) {
      this.#bridge.dispose(this.#handle);
      this.#disposed = true;
    }
  }

  #assertAlive(): void {
    if (this.#disposed) {
      throw new Error("Tensor has already been disposed");
    }
  }
}

/**
 * Block-wise 4-bit (`Q4_0`-style) quantized linear projection (~7.1x smaller than `f32`).
 * Packs 2 signed 4-bit weights per byte with one F16 scale per 32 weights.
 */
export class Q4Linear {
  readonly #bridge: NativeEngineBridge;
  readonly #handle: Q4LinearHandle;
  #disposed = false;

  private constructor(bridge: NativeEngineBridge, handle: Q4LinearHandle) {
    this.#bridge = bridge;
    this.#handle = handle;
  }

  /** Quantizes a 2-D `f32` weight tensor `[outFeatures, inFeatures]` into 4-bit blocks. */
  static fromWeight(bridge: NativeEngineBridge, weight: Tensor): Q4Linear {
    return new Q4Linear(bridge, bridge.q4FromWeight(weight.handle));
  }

  get outFeatures(): number {
    return this.#handle.outFeatures;
  }

  get inFeatures(): number {
    return this.#handle.inFeatures;
  }

  get storageBytes(): number {
    this.#assertAlive();
    return this.#bridge.q4StorageBytes(this.#handle);
  }

  get compressionRatio(): number {
    this.#assertAlive();
    return this.#bridge.q4CompressionRatio(this.#handle);
  }

  /** Computes `x @ W_q^T` for input tensor `x` of shape `[..., inFeatures]`. */
  forward(x: Tensor): Tensor {
    this.#assertAlive();
    return Tensor.fromHandle(this.#bridge, this.#bridge.q4Forward(this.#handle, x.handle));
  }

  dispose(): void {
    if (!this.#disposed) {
      this.#bridge.q4Dispose(this.#handle);
      this.#disposed = true;
    }
  }

  #assertAlive(): void {
    if (this.#disposed) {
      throw new Error("Q4Linear has already been disposed");
    }
  }
}
