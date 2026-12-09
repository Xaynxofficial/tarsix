export class WasmEngineBridge {
  #wasm;

  constructor(wasm) {
    this.#wasm = wasm;
  }

  static async instantiate(wasmBytes) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    return new WasmEngineBridge(instance.exports);
  }

  #withShape(shape, fn) {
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

  #readShape(id) {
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

  #wrap(id, opName, dtype = "f32", device = "cpu") {
    if (id === 0) throw new Error(`WASM ${opName} failed`);
    return { id, shape: this.#readShape(id), dtype, device };
  }

  zeros(shape, dtype = "f32", device = "cpu") {
    const id = this.#withShape(shape, (p, r) => this.#wasm.as_tensor_zeros(p, r));
    return this.#wrap(id, "as_tensor_zeros", dtype, device);
  }

  ones(shape, dtype = "f32", device = "cpu") {
    const id = this.#withShape(shape, (p, r) => this.#wasm.as_tensor_ones(p, r));
    return this.#wrap(id, "as_tensor_ones", dtype, device);
  }

  full(shape, value, dtype = "f32", device = "cpu") {
    const id = this.#withShape(shape, (p, r) => this.#wasm.as_tensor_full(p, r, value));
    return this.#wrap(id, "as_tensor_full", dtype, device);
  }

  arange(start, end, step, device = "cpu") {
    return this.#wrap(this.#wasm.as_tensor_arange(start, end, step), "as_tensor_arange", "f32", device);
  }

  eye(n, dtype = "f32", device = "cpu") {
    return this.#wrap(this.#wasm.as_tensor_eye(n), "as_tensor_eye", dtype, device);
  }

  fromF32(data, shape, device = "cpu") {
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

  toF32(handle) {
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

  add(lhs, rhs) {
    return this.#wrap(this.#wasm.as_tensor_add(lhs.id, rhs.id), "as_tensor_add", lhs.dtype, lhs.device);
  }

  sub(lhs, rhs) {
    return this.#wrap(this.#wasm.as_tensor_sub(lhs.id, rhs.id), "as_tensor_sub", lhs.dtype, lhs.device);
  }

  mul(lhs, rhs) {
    return this.#wrap(this.#wasm.as_tensor_mul(lhs.id, rhs.id), "as_tensor_mul", lhs.dtype, lhs.device);
  }

  div(lhs, rhs) {
    return this.#wrap(this.#wasm.as_tensor_div(lhs.id, rhs.id), "as_tensor_div", lhs.dtype, lhs.device);
  }

  matmul(lhs, rhs) {
    return this.#wrap(this.#wasm.as_tensor_matmul(lhs.id, rhs.id), "as_tensor_matmul", lhs.dtype, lhs.device);
  }

  neg(src) {
    return this.#wrap(this.#wasm.as_tensor_neg(src.id), "as_tensor_neg", src.dtype, src.device);
  }

  abs(src) {
    return this.#wrap(this.#wasm.as_tensor_abs(src.id), "as_tensor_abs", src.dtype, src.device);
  }

  exp(src) {
    return this.#wrap(this.#wasm.as_tensor_exp(src.id), "as_tensor_exp", src.dtype, src.device);
  }

  log(src) {
    return this.#wrap(this.#wasm.as_tensor_ln(src.id), "as_tensor_ln", src.dtype, src.device);
  }

  sqrt(src) {
    return this.#wrap(this.#wasm.as_tensor_sqrt(src.id), "as_tensor_sqrt", src.dtype, src.device);
  }

  pow(src, exponent) {
    return this.#wrap(this.#wasm.as_tensor_powf(src.id, exponent), "as_tensor_powf", src.dtype, src.device);
  }

  relu(src) {
    return this.#wrap(this.#wasm.as_tensor_relu(src.id), "as_tensor_relu", src.dtype, src.device);
  }

  sigmoid(src) {
    return this.#wrap(this.#wasm.as_tensor_sigmoid(src.id), "as_tensor_sigmoid", src.dtype, src.device);
  }

  tanh(src) {
    return this.#wrap(this.#wasm.as_tensor_tanh(src.id), "as_tensor_tanh", src.dtype, src.device);
  }

  gelu(src) {
    return this.#wrap(this.#wasm.as_tensor_gelu(src.id), "as_tensor_gelu", src.dtype, src.device);
  }

  silu(src) {
    return this.#wrap(this.#wasm.as_tensor_silu(src.id), "as_tensor_silu", src.dtype, src.device);
  }

  softmax(src, axis) {
    const resolvedAxis = axis < 0 ? src.shape.length + axis : axis;
    return this.#wrap(this.#wasm.as_tensor_softmax(src.id, resolvedAxis), "as_tensor_softmax", src.dtype, src.device);
  }

  rmsNorm(src, weight, eps = 1e-5) {
    return this.#wrap(this.#wasm.as_tensor_rms_norm(src.id, weight.id, eps), "as_tensor_rms_norm", src.dtype, src.device);
  }

  layerNorm(src, weight, bias = null, eps = 1e-5) {
    return this.#wrap(
      this.#wasm.as_tensor_layer_norm(src.id, weight.id, bias ? bias.id : 0, eps),
      "as_tensor_layer_norm",
      src.dtype,
      src.device,
    );
  }

  transpose(src, axisA, axisB) {
    return this.#wrap(this.#wasm.as_tensor_transpose(src.id, axisA, axisB), "as_tensor_transpose", src.dtype, src.device);
  }

  reshape(src, newShape) {
    const id = this.#withShape(newShape, (p, r) => this.#wasm.as_tensor_reshape(src.id, p, r));
    return this.#wrap(id, "as_tensor_reshape", src.dtype, src.device);
  }

  unsqueeze(src, axis) {
    return this.#wrap(this.#wasm.as_tensor_unsqueeze(src.id, axis), "as_tensor_unsqueeze", src.dtype, src.device);
  }

  squeeze(src, axis) {
    return this.#wrap(this.#wasm.as_tensor_squeeze(src.id, axis), "as_tensor_squeeze", src.dtype, src.device);
  }

  contiguous(src) {
    return this.#wrap(this.#wasm.as_tensor_contiguous(src.id), "as_tensor_contiguous", src.dtype, src.device);
  }

  sum(src, axis, keepdim = false) {
    const id =
      axis === undefined
        ? this.#wasm.as_tensor_sum(src.id)
        : this.#wasm.as_tensor_sum_axis(src.id, axis < 0 ? src.shape.length + axis : axis, keepdim ? 1 : 0);
    return this.#wrap(id, "as_tensor_sum", src.dtype, src.device);
  }

  mean(src, axis, keepdim = false) {
    const id =
      axis === undefined
        ? this.#wasm.as_tensor_mean(src.id)
        : this.#wasm.as_tensor_mean_axis(src.id, axis < 0 ? src.shape.length + axis : axis, keepdim ? 1 : 0);
    return this.#wrap(id, "as_tensor_mean", src.dtype, src.device);
  }

  max(src, axis, keepdim = false) {
    const id =
      axis === undefined
        ? this.#wasm.as_tensor_max(src.id)
        : this.#wasm.as_tensor_max_axis(src.id, axis < 0 ? src.shape.length + axis : axis, keepdim ? 1 : 0);
    return this.#wrap(id, "as_tensor_max", src.dtype, src.device);
  }

  min(src, axis, keepdim = false) {
    const id =
      axis === undefined
        ? this.#wasm.as_tensor_min(src.id)
        : this.#wasm.as_tensor_min_axis(src.id, axis < 0 ? src.shape.length + axis : axis, keepdim ? 1 : 0);
    return this.#wrap(id, "as_tensor_min", src.dtype, src.device);
  }

  dispose(handle) {
    this.#wasm.as_tensor_dispose(handle.id);
  }

  q4FromWeight(weight) {
    const id = this.#wasm.as_q4_from_weight(weight.id);
    if (id === 0) throw new Error("WASM as_q4_from_weight failed (expected 2-D f32 tensor)");
    return {
      id,
      outFeatures: weight.shape[0] ?? 0,
      inFeatures: weight.shape[1] ?? 0,
    };
  }

  q4Forward(layer, x) {
    return this.#wrap(this.#wasm.as_q4_forward(layer.id, x.id), "as_q4_forward", x.dtype, x.device);
  }

  q4StorageBytes(layer) {
    return this.#wasm.as_q4_storage_bytes(layer.id);
  }

  q4CompressionRatio(layer) {
    return this.#wasm.as_q4_compression_ratio(layer.id);
  }

  q4Dispose(layer) {
    this.#wasm.as_q4_dispose(layer.id);
  }

  liveTensorCount() {
    return this.#wasm.as_live_tensor_count();
  }
}
