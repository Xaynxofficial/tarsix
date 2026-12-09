import type { Device, DType, NativeEngineBridge, Q4LinearHandle, TensorHandle } from "./types.js";

interface AsWasmExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  as_alloc_f32(len: number): number;
  as_free_f32(ptr: number, len: number): void;
  as_alloc_u32(len: number): number;
  as_free_u32(ptr: number, len: number): void;
  as_tensor_zeros(shapePtr: number, rank: number): number;
  as_tensor_ones(shapePtr: number, rank: number): number;
  as_tensor_full(shapePtr: number, rank: number, value: number): number;
  as_tensor_arange(start: number, end: number, step: number): number;
  as_tensor_eye(n: number): number;
  as_tensor_from_f32(dataPtr: number, dataLen: number, shapePtr: number, rank: number): number;
  as_tensor_add(a: number, b: number): number;
  as_tensor_sub(a: number, b: number): number;
  as_tensor_mul(a: number, b: number): number;
  as_tensor_div(a: number, b: number): number;
  as_tensor_matmul(a: number, b: number): number;
  as_tensor_neg(a: number): number;
  as_tensor_abs(a: number): number;
  as_tensor_exp(a: number): number;
  as_tensor_ln(a: number): number;
  as_tensor_sqrt(a: number): number;
  as_tensor_powf(a: number, exponent: number): number;
  as_tensor_relu(a: number): number;
  as_tensor_sigmoid(a: number): number;
  as_tensor_tanh(a: number): number;
  as_tensor_gelu(a: number): number;
  as_tensor_silu(a: number): number;
  as_tensor_softmax(a: number, axis: number): number;
  as_tensor_rms_norm(a: number, weight: number, eps: number): number;
  as_tensor_layer_norm(a: number, weight: number, bias: number, eps: number): number;
  as_tensor_transpose(a: number, axisA: number, axisB: number): number;
  as_tensor_reshape(a: number, shapePtr: number, rank: number): number;
  as_tensor_unsqueeze(a: number, axis: number): number;
  as_tensor_squeeze(a: number, axis: number): number;
  as_tensor_contiguous(a: number): number;
  as_tensor_sum(a: number): number;
  as_tensor_sum_axis(a: number, axis: number, keepdim: number): number;
  as_tensor_mean(a: number): number;
  as_tensor_mean_axis(a: number, axis: number, keepdim: number): number;
  as_tensor_max(a: number): number;
  as_tensor_max_axis(a: number, axis: number, keepdim: number): number;
  as_tensor_min(a: number): number;
  as_tensor_min_axis(a: number, axis: number, keepdim: number): number;
  as_q4_from_weight(weightId: number): number;
  as_q4_forward(q4Id: number, xId: number): number;
  as_q4_storage_bytes(q4Id: number): number;
  as_q4_compression_ratio(q4Id: number): number;
  as_q4_dispose(q4Id: number): void;
  as_tensor_numel(id: number): number;
  as_tensor_rank(id: number): number;
  as_tensor_shape(id: number, outPtr: number, outLen: number): number;
  as_tensor_read_f32(id: number, outPtr: number, outLen: number): number;
  as_tensor_dispose(id: number): void;
  as_live_tensor_count(): number;
}

/**
 * Live WebAssembly bridge connecting `tarsix` to the compiled Rust `as_wasm.wasm` binary
 * in both Node.js and Web Browsers.
 */
export class WasmEngineBridge implements NativeEngineBridge {
  readonly #wasm: AsWasmExports;

  private constructor(wasm: AsWasmExports) {
    this.#wasm = wasm;
  }

  static async instantiate(wasmBytes: BufferSource): Promise<WasmEngineBridge> {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    return new WasmEngineBridge(instance.exports as AsWasmExports);
  }

  #withShape<T>(shape: readonly number[], fn: (ptr: number, rank: number) => T): T {
    const rank = shape.length;
    const ptr = rank > 0 ? this.#wasm.as_alloc_u32(rank) : 0;
    try {
      if (rank > 0) {
        new Uint32Array(this.#wasm.memory.buffer, ptr, rank).set(shape);
      }
      return fn(ptr, rank);
    } finally {
      if (rank > 0) {
        this.#wasm.as_free_u32(ptr, rank);
      }
    }
  }

  #readShape(id: number): number[] {
    const rank = this.#wasm.as_tensor_rank(id);
    if (rank === 0) return [];
    const ptr = this.#wasm.as_alloc_u32(rank);
    try {
      const rc = this.#wasm.as_tensor_shape(id, ptr, rank);
      if (rc !== 0) throw new Error(`WASM as_tensor_shape failed with code ${rc}`);
      return Array.from(new Uint32Array(this.#wasm.memory.buffer, ptr, rank));
    } finally {
      this.#wasm.as_free_u32(ptr, rank);
    }
  }

  #wrap(id: number, opName: string, dtype: DType = "f32", device: Device = "cpu"): TensorHandle {
    if (id === 0) throw new Error(`WASM ${opName} failed`);
    return { id, shape: this.#readShape(id), dtype, device };
  }

  zeros(shape: readonly number[], dtype: DType = "f32", device: Device = "cpu"): TensorHandle {
    const id = this.#withShape(shape, (p, r) => this.#wasm.as_tensor_zeros(p, r));
    return this.#wrap(id, "as_tensor_zeros", dtype, device);
  }

  ones(shape: readonly number[], dtype: DType = "f32", device: Device = "cpu"): TensorHandle {
    const id = this.#withShape(shape, (p, r) => this.#wasm.as_tensor_ones(p, r));
    return this.#wrap(id, "as_tensor_ones", dtype, device);
  }

  full(shape: readonly number[], value: number, dtype: DType = "f32", device: Device = "cpu"): TensorHandle {
    const id = this.#withShape(shape, (p, r) => this.#wasm.as_tensor_full(p, r, value));
    return this.#wrap(id, "as_tensor_full", dtype, device);
  }

  arange(start: number, end: number, step: number, device: Device = "cpu"): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_arange(start, end, step), "as_tensor_arange", "f32", device);
  }

  eye(n: number, dtype: DType = "f32", device: Device = "cpu"): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_eye(n), "as_tensor_eye", dtype, device);
  }

  fromF32(data: Float32Array, shape: readonly number[], device: Device = "cpu"): TensorHandle {
    const dataPtr = data.length > 0 ? this.#wasm.as_alloc_f32(data.length) : 0;
    try {
      if (data.length > 0) {
        new Float32Array(this.#wasm.memory.buffer, dataPtr, data.length).set(data);
      }
      const id = this.#withShape(shape, (sp, r) =>
        this.#wasm.as_tensor_from_f32(dataPtr, data.length, sp, r),
      );
      return this.#wrap(id, "as_tensor_from_f32", "f32", device);
    } finally {
      if (data.length > 0) {
        this.#wasm.as_free_f32(dataPtr, data.length);
      }
    }
  }

  toF32(handle: TensorHandle): Float32Array {
    const n = this.#wasm.as_tensor_numel(handle.id);
    if (n === 0) return new Float32Array(0);
    const outPtr = this.#wasm.as_alloc_f32(n);
    try {
      const rc = this.#wasm.as_tensor_read_f32(handle.id, outPtr, n);
      if (rc !== 0) throw new Error(`WASM as_tensor_read_f32 failed with code ${rc}`);
      return new Float32Array(this.#wasm.memory.buffer, outPtr, n).slice();
    } finally {
      this.#wasm.as_free_f32(outPtr, n);
    }
  }

  add(lhs: TensorHandle, rhs: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_add(lhs.id, rhs.id), "as_tensor_add", lhs.dtype, lhs.device);
  }

  sub(lhs: TensorHandle, rhs: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_sub(lhs.id, rhs.id), "as_tensor_sub", lhs.dtype, lhs.device);
  }

  mul(lhs: TensorHandle, rhs: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_mul(lhs.id, rhs.id), "as_tensor_mul", lhs.dtype, lhs.device);
  }

  div(lhs: TensorHandle, rhs: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_div(lhs.id, rhs.id), "as_tensor_div", lhs.dtype, lhs.device);
  }

  matmul(lhs: TensorHandle, rhs: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_matmul(lhs.id, rhs.id), "as_tensor_matmul", lhs.dtype, lhs.device);
  }

  neg(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_neg(src.id), "as_tensor_neg", src.dtype, src.device);
  }

  abs(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_abs(src.id), "as_tensor_abs", src.dtype, src.device);
  }

  exp(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_exp(src.id), "as_tensor_exp", src.dtype, src.device);
  }

  log(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_ln(src.id), "as_tensor_ln", src.dtype, src.device);
  }

  sqrt(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_sqrt(src.id), "as_tensor_sqrt", src.dtype, src.device);
  }

  pow(src: TensorHandle, exponent: number): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_powf(src.id, exponent), "as_tensor_powf", src.dtype, src.device);
  }

  relu(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_relu(src.id), "as_tensor_relu", src.dtype, src.device);
  }

  sigmoid(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_sigmoid(src.id), "as_tensor_sigmoid", src.dtype, src.device);
  }

  tanh(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_tanh(src.id), "as_tensor_tanh", src.dtype, src.device);
  }

  gelu(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_gelu(src.id), "as_tensor_gelu", src.dtype, src.device);
  }

  silu(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_silu(src.id), "as_tensor_silu", src.dtype, src.device);
  }

  softmax(src: TensorHandle, axis: number): TensorHandle {
    const resolvedAxis = axis < 0 ? src.shape.length + axis : axis;
    return this.#wrap(this.#wasm.as_tensor_softmax(src.id, resolvedAxis), "as_tensor_softmax", src.dtype, src.device);
  }

  rmsNorm(src: TensorHandle, weight: TensorHandle, eps = 1e-5): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_rms_norm(src.id, weight.id, eps), "as_tensor_rms_norm", src.dtype, src.device);
  }

  layerNorm(src: TensorHandle, weight: TensorHandle, bias: TensorHandle | null = null, eps = 1e-5): TensorHandle {
    return this.#wrap(
      this.#wasm.as_tensor_layer_norm(src.id, weight.id, bias ? bias.id : 0, eps),
      "as_tensor_layer_norm",
      src.dtype,
      src.device,
    );
  }

  transpose(src: TensorHandle, axisA: number, axisB: number): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_transpose(src.id, axisA, axisB), "as_tensor_transpose", src.dtype, src.device);
  }

  reshape(src: TensorHandle, newShape: readonly number[]): TensorHandle {
    const id = this.#withShape(newShape, (p, r) => this.#wasm.as_tensor_reshape(src.id, p, r));
    return this.#wrap(id, "as_tensor_reshape", src.dtype, src.device);
  }

  unsqueeze(src: TensorHandle, axis: number): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_unsqueeze(src.id, axis), "as_tensor_unsqueeze", src.dtype, src.device);
  }

  squeeze(src: TensorHandle, axis: number): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_squeeze(src.id, axis), "as_tensor_squeeze", src.dtype, src.device);
  }

  contiguous(src: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_tensor_contiguous(src.id), "as_tensor_contiguous", src.dtype, src.device);
  }

  sum(src: TensorHandle, axis?: number, keepdim = false): TensorHandle {
    const id =
      axis === undefined
        ? this.#wasm.as_tensor_sum(src.id)
        : this.#wasm.as_tensor_sum_axis(src.id, axis < 0 ? src.shape.length + axis : axis, keepdim ? 1 : 0);
    return this.#wrap(id, "as_tensor_sum", src.dtype, src.device);
  }

  mean(src: TensorHandle, axis?: number, keepdim = false): TensorHandle {
    const id =
      axis === undefined
        ? this.#wasm.as_tensor_mean(src.id)
        : this.#wasm.as_tensor_mean_axis(src.id, axis < 0 ? src.shape.length + axis : axis, keepdim ? 1 : 0);
    return this.#wrap(id, "as_tensor_mean", src.dtype, src.device);
  }

  max(src: TensorHandle, axis?: number, keepdim = false): TensorHandle {
    const id =
      axis === undefined
        ? this.#wasm.as_tensor_max(src.id)
        : this.#wasm.as_tensor_max_axis(src.id, axis < 0 ? src.shape.length + axis : axis, keepdim ? 1 : 0);
    return this.#wrap(id, "as_tensor_max", src.dtype, src.device);
  }

  min(src: TensorHandle, axis?: number, keepdim = false): TensorHandle {
    const id =
      axis === undefined
        ? this.#wasm.as_tensor_min(src.id)
        : this.#wasm.as_tensor_min_axis(src.id, axis < 0 ? src.shape.length + axis : axis, keepdim ? 1 : 0);
    return this.#wrap(id, "as_tensor_min", src.dtype, src.device);
  }

  dispose(handle: TensorHandle): void {
    this.#wasm.as_tensor_dispose(handle.id);
  }

  q4FromWeight(weight: TensorHandle): Q4LinearHandle {
    const id = this.#wasm.as_q4_from_weight(weight.id);
    if (id === 0) throw new Error("WASM as_q4_from_weight failed (expected 2-D f32 tensor)");
    return {
      id,
      outFeatures: weight.shape[0] ?? 0,
      inFeatures: weight.shape[1] ?? 0,
    };
  }

  q4Forward(layer: Q4LinearHandle, x: TensorHandle): TensorHandle {
    return this.#wrap(this.#wasm.as_q4_forward(layer.id, x.id), "as_q4_forward", x.dtype, x.device);
  }

  q4StorageBytes(layer: Q4LinearHandle): number {
    return this.#wasm.as_q4_storage_bytes(layer.id);
  }

  q4CompressionRatio(layer: Q4LinearHandle): number {
    return this.#wasm.as_q4_compression_ratio(layer.id);
  }

  q4Dispose(layer: Q4LinearHandle): void {
    this.#wasm.as_q4_dispose(layer.id);
  }

  liveTensorCount(): number {
    return this.#wasm.as_live_tensor_count();
  }
}
