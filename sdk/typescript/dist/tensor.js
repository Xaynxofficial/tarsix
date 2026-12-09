export class Tensor {
  #bridge;
  #handle;
  #disposed = false;

  constructor(bridge, handle) {
    this.#bridge = bridge;
    this.#handle = handle;
  }

  static fromHandle(bridge, handle) {
    return new Tensor(bridge, handle);
  }

  static zeros(bridge, shape, dtype = "f32", device = "cpu") {
    return new Tensor(bridge, bridge.zeros(shape, dtype, device));
  }

  static ones(bridge, shape, dtype = "f32", device = "cpu") {
    return new Tensor(bridge, bridge.ones(shape, dtype, device));
  }

  static full(bridge, shape, value, dtype = "f32", device = "cpu") {
    return new Tensor(bridge, bridge.full(shape, value, dtype, device));
  }

  static arange(bridge, start, end, step = 1, device = "cpu") {
    return new Tensor(bridge, bridge.arange(start, end, step, device));
  }

  static eye(bridge, n, dtype = "f32", device = "cpu") {
    return new Tensor(bridge, bridge.eye(n, dtype, device));
  }

  static fromF32(bridge, data, shape, device = "cpu") {
    const arr = data instanceof Float32Array ? data : new Float32Array(data);
    return new Tensor(bridge, bridge.fromF32(arr, shape, device));
  }

  get shape() {
    return this.#handle.shape;
  }

  get rank() {
    return this.#handle.shape.length;
  }

  get numel() {
    return this.#handle.shape.reduce((acc, d) => acc * d, 1);
  }

  get dtype() {
    return this.#handle.dtype;
  }

  get device() {
    return this.#handle.device;
  }

  get handle() {
    this.#assertAlive();
    return this.#handle;
  }

  add(other) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.add(this.#handle, other.handle));
  }

  sub(other) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.sub(this.#handle, other.handle));
  }

  mul(other) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.mul(this.#handle, other.handle));
  }

  div(other) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.div(this.#handle, other.handle));
  }

  matmul(other) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.matmul(this.#handle, other.handle));
  }

  neg() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.neg(this.#handle));
  }

  abs() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.abs(this.#handle));
  }

  exp() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.exp(this.#handle));
  }

  log() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.log(this.#handle));
  }

  sqrt() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.sqrt(this.#handle));
  }

  pow(exponent) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.pow(this.#handle, exponent));
  }

  relu() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.relu(this.#handle));
  }

  sigmoid() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.sigmoid(this.#handle));
  }

  tanh() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.tanh(this.#handle));
  }

  gelu() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.gelu(this.#handle));
  }

  silu() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.silu(this.#handle));
  }

  softmax(axis = -1) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.softmax(this.#handle, axis));
  }

  rmsNorm(weight, eps = 1e-5) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.rmsNorm(this.#handle, weight.handle, eps));
  }

  layerNorm(weight, bias, eps = 1e-5) {
    this.#assertAlive();
    return new Tensor(
      this.#bridge,
      this.#bridge.layerNorm(this.#handle, weight.handle, bias ? bias.handle : null, eps),
    );
  }

  transpose(axisA, axisB) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.transpose(this.#handle, axisA, axisB));
  }

  reshape(newShape) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.reshape(this.#handle, newShape));
  }

  unsqueeze(axis) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.unsqueeze(this.#handle, axis));
  }

  squeeze(axis) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.squeeze(this.#handle, axis));
  }

  contiguous() {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.contiguous(this.#handle));
  }

  sum(axis, keepdim = false) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.sum(this.#handle, axis, keepdim));
  }

  mean(axis, keepdim = false) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.mean(this.#handle, axis, keepdim));
  }

  max(axis, keepdim = false) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.max(this.#handle, axis, keepdim));
  }

  min(axis, keepdim = false) {
    this.#assertAlive();
    return new Tensor(this.#bridge, this.#bridge.min(this.#handle, axis, keepdim));
  }

  toF32Array() {
    this.#assertAlive();
    return this.#bridge.toF32(this.#handle);
  }

  dispose() {
    if (!this.#disposed) {
      this.#bridge.dispose(this.#handle);
      this.#disposed = true;
    }
  }

  #assertAlive() {
    if (this.#disposed) {
      throw new Error("Tensor has already been disposed");
    }
  }
}

export class Q4Linear {
  #bridge;
  #handle;
  #disposed = false;

  constructor(bridge, handle) {
    this.#bridge = bridge;
    this.#handle = handle;
  }

  static fromWeight(bridge, weight) {
    return new Q4Linear(bridge, bridge.q4FromWeight(weight.handle));
  }

  get outFeatures() {
    return this.#handle.outFeatures;
  }

  get inFeatures() {
    return this.#handle.inFeatures;
  }

  get storageBytes() {
    this.#assertAlive();
    return this.#bridge.q4StorageBytes(this.#handle);
  }

  get compressionRatio() {
    this.#assertAlive();
    return this.#bridge.q4CompressionRatio(this.#handle);
  }

  forward(x) {
    this.#assertAlive();
    return Tensor.fromHandle(this.#bridge, this.#bridge.q4Forward(this.#handle, x.handle));
  }

  dispose() {
    if (!this.#disposed) {
      this.#bridge.q4Dispose(this.#handle);
      this.#disposed = true;
    }
  }

  #assertAlive() {
    if (this.#disposed) {
      throw new Error("Q4Linear has already been disposed");
    }
  }
}
