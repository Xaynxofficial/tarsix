import assert from "node:assert/strict";
import { createEngine, Q4Linear, Tensor } from "./dist/index.js";

function approxEqual(actual, expected, tol = 1e-4, label = "") {
  assert.equal(actual.length, expected.length, `${label}: length mismatch`);
  for (let i = 0; i < expected.length; i++) {
    const diff = Math.abs(actual[i] - expected[i]);
    assert.ok(
      diff <= tol,
      `${label}[${i}]: expected ${expected[i]}, got ${actual[i]} (diff=${diff} > ${tol})`,
    );
  }
}

const engine = await createEngine();
assert.equal(engine.liveTensorCount(), 0);

// 1. Core v0.1.0 backward compatibility + authoritative broadcast shape
{
  const a = Tensor.fromF32(engine, [1, 2, 3, 4], [2, 2]);
  const b = Tensor.fromF32(engine, [5, 6, 7, 8], [2, 2]);
  const bias = Tensor.fromF32(engine, [1, -2], [1, 2]);

  const c = a.matmul(b);
  const out = c.add(bias);
  // Reverse broadcast: [1, 2] + [2, 2] must have shape [2, 2]
  const outRev = bias.add(c);
  const mean = out.mean();

  assert.deepEqual(c.shape, [2, 2]);
  assert.deepEqual(out.shape, [2, 2]);
  assert.deepEqual(outRev.shape, [2, 2]);
  assert.deepEqual(Array.from(c.toF32Array()), [19, 22, 43, 50]);
  assert.deepEqual(Array.from(out.toF32Array()), [20, 20, 44, 48]);
  assert.deepEqual(Array.from(outRev.toF32Array()), [20, 20, 44, 48]);
  assert.deepEqual(Array.from(mean.toF32Array()), [33]);

  for (const t of [a, b, bias, c, out, outRev, mean]) t.dispose();
}

// 2. Constructors & view ops (full, arange, eye, unsqueeze, squeeze, contiguous, batched matmul)
{
  const f = Tensor.full(engine, [2, 3], 3.5);
  assert.deepEqual(f.shape, [2, 3]);
  assert.equal(f.rank, 2);
  assert.equal(f.numel, 6);
  approxEqual(f.toF32Array(), [3.5, 3.5, 3.5, 3.5, 3.5, 3.5], 1e-6, "full");

  const ar = Tensor.arange(engine, 0, 5, 1);
  assert.deepEqual(ar.shape, [5]);
  approxEqual(ar.toF32Array(), [0, 1, 2, 3, 4], 1e-6, "arange");

  const id = Tensor.eye(engine, 3);
  assert.deepEqual(id.shape, [3, 3]);
  approxEqual(id.toF32Array(), [1, 0, 0, 0, 1, 0, 0, 0, 1], 1e-6, "eye");

  const unsq = ar.unsqueeze(0);
  assert.deepEqual(unsq.shape, [1, 5]);
  const sq = unsq.squeeze(0);
  assert.deepEqual(sq.shape, [5]);

  const tr = f.transpose(0, 1);
  const cont = tr.contiguous();
  assert.deepEqual(cont.shape, [3, 2]);

  // Batched 3D matmul: [2, 2, 3] @ [2, 3, 2] -> [2, 2, 2]
  const bm1 = Tensor.ones(engine, [2, 2, 3]);
  const bm2 = Tensor.full(engine, [2, 3, 2], 2);
  const bmOut = bm1.matmul(bm2);
  assert.deepEqual(bmOut.shape, [2, 2, 2]);
  approxEqual(bmOut.toF32Array(), [6, 6, 6, 6, 6, 6, 6, 6], 1e-5, "batched matmul");

  for (const t of [f, ar, id, unsq, sq, tr, cont, bm1, bm2, bmOut]) t.dispose();
}

// 3. Math & Neural Activations (neg, abs, exp, log, sqrt, pow, relu, sigmoid, tanh, gelu, silu)
{
  const x = Tensor.fromF32(engine, [-2, -1, 0, 1, 2], [5]);
  const pos = Tensor.fromF32(engine, [1, 4, 9, 16], [4]);

  const neg = x.neg();
  const abs = x.abs();
  const relu = x.relu();
  const sig = x.sigmoid();
  const th = x.tanh();
  const gelu = x.gelu();
  const silu = x.silu();
  const sq = pos.sqrt();
  const pw = pos.pow(0.5);
  const lg = pos.log();
  const ex = lg.exp();

  approxEqual(neg.toF32Array(), [2, 1, 0, -1, -2], 1e-6, "neg");
  approxEqual(abs.toF32Array(), [2, 1, 0, 1, 2], 1e-6, "abs");
  approxEqual(relu.toF32Array(), [0, 0, 0, 1, 2], 1e-6, "relu");
  approxEqual(
    sig.toF32Array(),
    [-2, -1, 0, 1, 2].map((v) => 1 / (1 + Math.exp(-v))),
    1e-5,
    "sigmoid",
  );
  approxEqual(th.toF32Array(), [-2, -1, 0, 1, 2].map(Math.tanh), 1e-5, "tanh");
  approxEqual(
    silu.toF32Array(),
    [-2, -1, 0, 1, 2].map((v) => v / (1 + Math.exp(-v))),
    1e-5,
    "silu",
  );
  // GELU(0) = 0, GELU(1) ~= 0.8412, GELU(-1) ~= -0.1588
  const geluVals = gelu.toF32Array();
  assert.ok(Math.abs(geluVals[2]) < 1e-6, "gelu(0)");
  assert.ok(Math.abs(geluVals[3] - 0.8412) < 1e-3, "gelu(1)");
  assert.ok(Math.abs(geluVals[1] - -0.1588) < 1e-3, "gelu(-1)");
  approxEqual(sq.toF32Array(), [1, 2, 3, 4], 1e-5, "sqrt");
  approxEqual(pw.toF32Array(), [1, 2, 3, 4], 1e-5, "pow");
  approxEqual(ex.toF32Array(), [1, 4, 9, 16], 1e-4, "exp(log(x))");

  for (const t of [x, pos, neg, abs, relu, sig, th, gelu, silu, sq, pw, lg, ex]) t.dispose();
}

// 4. Softmax, RMSNorm, LayerNorm & Axis-Aware Reductions
{
  const logits = Tensor.fromF32(engine, [1, 2, 3, 1000, 1001, 1002], [2, 3]);
  const probs = logits.softmax(-1);
  assert.deepEqual(probs.shape, [2, 3]);
  const pv = probs.toF32Array();
  // Shift invariance: row 0 and row 1 should be identical and sum to 1
  approxEqual(pv.slice(0, 3), pv.slice(3, 6), 1e-5, "softmax shift invariance");
  assert.ok(Math.abs(pv[0] + pv[1] + pv[2] - 1.0) < 1e-5, "softmax sum=1");

  const rowSums = logits.sum(1, false);
  const colMax = logits.max(0, true);
  const colMin = logits.min(0, false);
  const gMax = logits.max();
  const gMin = logits.min();

  assert.deepEqual(rowSums.shape, [2]);
  approxEqual(rowSums.toF32Array(), [6, 3003], 1e-4, "sum axis=1");
  assert.deepEqual(colMax.shape, [1, 3]);
  approxEqual(colMax.toF32Array(), [1000, 1001, 1002], 1e-4, "max axis=0 keepdim");
  assert.deepEqual(colMin.shape, [3]);
  approxEqual(colMin.toF32Array(), [1, 2, 3], 1e-4, "min axis=0");
  approxEqual(gMax.toF32Array(), [1002], 1e-4, "global max");
  approxEqual(gMin.toF32Array(), [1], 1e-4, "global min");

  // RMSNorm & LayerNorm
  const h = Tensor.fromF32(engine, [3, 4], [1, 2]);
  const w = Tensor.ones(engine, [2]);
  const b = Tensor.zeros(engine, [2]);
  const rms = h.rmsNorm(w, 0);
  // rms = sqrt((9+16)/2) = sqrt(12.5) = 3.5355339
  approxEqual(rms.toF32Array(), [3 / Math.sqrt(12.5), 4 / Math.sqrt(12.5)], 1e-4, "rmsNorm");

  const ln = h.layerNorm(w, b, 1e-5);
  approxEqual(ln.toF32Array(), [-1, 1], 1e-3, "layerNorm");

  for (const t of [logits, probs, rowSums, colMax, colMin, gMax, gMin, h, w, b, rms, ln]) {
    t.dispose();
  }
}

// 5. 4-Bit Quantized Linear (`Q4Linear`, ~7.1x compression)
{
  const outF = 16;
  const inF = 64;
  const weightData = new Float32Array(outF * inF);
  for (let i = 0; i < weightData.length; i++) {
    weightData[i] = Math.sin(i * 0.13) * 0.5;
  }
  const weight = Tensor.fromF32(engine, weightData, [outF, inF]);
  const q4 = Q4Linear.fromWeight(engine, weight);

  assert.equal(q4.outFeatures, outF);
  assert.equal(q4.inFeatures, inF);
  assert.ok(q4.compressionRatio > 6.5, `expected >6.5x compression, got ${q4.compressionRatio}`);
  assert.ok(q4.storageBytes < weightData.byteLength / 6, "q4 storage bytes");

  const xData = new Float32Array(2 * inF).fill(0.25);
  const x = Tensor.fromF32(engine, xData, [2, inF]);
  const wt = weight.transpose(0, 1);
  const refOut = x.matmul(wt);
  const q4Out = q4.forward(x);

  assert.deepEqual(q4Out.shape, [2, outF]);
  approxEqual(q4Out.toF32Array(), refOut.toF32Array(), 0.2, "Q4Linear vs FP32");

  q4.dispose();
  for (const t of [weight, x, wt, refOut, q4Out]) t.dispose();
}

// Zero memory leak verification
assert.equal(engine.liveTensorCount(), 0, "all tensors must be disposed cleanly");

console.log("tarsix v0.2.0 test suite PASSED (all ops, norms, reductions, Q4Linear, zero leaks)!");
