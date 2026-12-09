//! Zero-dependency WebAssembly (`wasm32-unknown-unknown`) & C-ABI engine bridge
//! for the TypeScript (`tarsix`), Python (`ctypes`), and C/C++ (`tarsix.h`) SDKs.
//!
//! All `unsafe` pointer dereferencing is strictly confined to this thin FFI boundary,
//! validating non-null pointers and bounds before invoking safe `as_tensor::Tensor`
//! and `as_llm::Q4Linear` operations.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use as_core::DType;
use as_llm::Q4Linear;
use as_tensor::Tensor;

struct Registry {
    next_id: u32,
    tensors: HashMap<u32, Tensor>,
    next_q4_id: u32,
    q4_layers: HashMap<u32, Q4Linear>,
}

fn registry() -> &'static Mutex<Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| {
        Mutex::new(Registry {
            next_id: 1,
            tensors: HashMap::new(),
            next_q4_id: 1,
            q4_layers: HashMap::new(),
        })
    })
}

fn store(t: Tensor) -> u32 {
    let Ok(mut reg) = registry().lock() else {
        return 0;
    };
    let id = reg.next_id;
    reg.next_id = reg.next_id.wrapping_add(1).max(1);
    reg.tensors.insert(id, t);
    id
}

fn fetch(id: u32) -> Option<Tensor> {
    let reg = registry().lock().ok()?;
    reg.tensors.get(&id).cloned()
}

fn store_q4(layer: Q4Linear) -> u32 {
    let Ok(mut reg) = registry().lock() else {
        return 0;
    };
    let id = reg.next_q4_id;
    reg.next_q4_id = reg.next_q4_id.wrapping_add(1).max(1);
    reg.q4_layers.insert(id, layer);
    id
}

fn fetch_q4(id: u32) -> Option<Q4Linear> {
    let reg = registry().lock().ok()?;
    reg.q4_layers.get(&id).cloned()
}

/// Allocates a buffer of `len` `f32` elements in linear memory for host writes.
#[unsafe(no_mangle)]
pub extern "C" fn as_alloc_f32(len: usize) -> *mut f32 {
    let mut v = vec![0.0f32; len];
    let ptr = v.as_mut_ptr();
    core::mem::forget(v);
    ptr
}

/// Frees a buffer previously allocated with `as_alloc_f32`.
#[unsafe(no_mangle)]
pub extern "C" fn as_free_f32(ptr: *mut f32, len: usize) {
    if !ptr.is_null() {
        // SAFETY: `ptr` and `len` must match a prior `as_alloc_f32` allocation.
        let _ = unsafe { Vec::from_raw_parts(ptr, len, len) };
    }
}

/// Allocates a buffer of `len` `u32` elements in linear memory for shape descriptors.
#[unsafe(no_mangle)]
pub extern "C" fn as_alloc_u32(len: usize) -> *mut u32 {
    let mut v = vec![0u32; len];
    let ptr = v.as_mut_ptr();
    core::mem::forget(v);
    ptr
}

/// Frees a buffer previously allocated with `as_alloc_u32`.
#[unsafe(no_mangle)]
pub extern "C" fn as_free_u32(ptr: *mut u32, len: usize) {
    if !ptr.is_null() {
        // SAFETY: `ptr` and `len` must match a prior `as_alloc_u32` allocation.
        let _ = unsafe { Vec::from_raw_parts(ptr, len, len) };
    }
}

fn read_shape(shape_ptr: *const u32, rank: usize) -> Option<Vec<usize>> {
    if rank == 0 {
        return Some(Vec::new());
    }
    if shape_ptr.is_null() {
        return None;
    }
    // SAFETY: Caller passes valid `rank`-element `u32` array in linear memory.
    let slice = unsafe { core::slice::from_raw_parts(shape_ptr, rank) };
    Some(slice.iter().map(|&d| d as usize).collect())
}

// ---------------------------------------------------------------------------
// Tensor Constructors
// ---------------------------------------------------------------------------

/// Creates a zero-filled `F32` tensor. Returns handle `> 0`, or `0` on error.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_zeros(shape_ptr: *const u32, rank: usize) -> u32 {
    let Some(shape) = read_shape(shape_ptr, rank) else {
        return 0;
    };
    Tensor::zeros(shape, DType::F32).map_or(0, store)
}

/// Creates a one-filled `F32` tensor. Returns handle `> 0`, or `0` on error.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_ones(shape_ptr: *const u32, rank: usize) -> u32 {
    let Some(shape) = read_shape(shape_ptr, rank) else {
        return 0;
    };
    Tensor::ones(shape, DType::F32).map_or(0, store)
}

/// Creates an `F32` tensor filled with `value`. Returns handle `> 0`, or `0` on error.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_full(shape_ptr: *const u32, rank: usize, value: f32) -> u32 {
    let Some(shape) = read_shape(shape_ptr, rank) else {
        return 0;
    };
    Tensor::full(shape, f64::from(value), DType::F32).map_or(0, store)
}

/// Creates a 1-D `F32` tensor with evenly spaced values `[start, end)` by `step`.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_arange(start: f32, end: f32, step: f32) -> u32 {
    Tensor::arange_f32(start, end, step).map_or(0, store)
}

/// Creates an `n x n` `F32` identity matrix.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_eye(n: usize) -> u32 {
    Tensor::eye(n, DType::F32).map_or(0, store)
}

/// Creates an `F32` tensor from linear memory slice and shape.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_from_f32(
    data_ptr: *const f32,
    data_len: usize,
    shape_ptr: *const u32,
    rank: usize,
) -> u32 {
    let Some(shape) = read_shape(shape_ptr, rank) else {
        return 0;
    };
    let data = if data_len == 0 {
        &[]
    } else if data_ptr.is_null() {
        return 0;
    } else {
        // SAFETY: Caller passes valid `data_len`-element `f32` array in linear memory.
        unsafe { core::slice::from_raw_parts(data_ptr, data_len) }
    };
    Tensor::from_f32(data, shape).map_or(0, store)
}

// ---------------------------------------------------------------------------
// Binary & Matrix Operations
// ---------------------------------------------------------------------------

/// Element-wise broadcast addition.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_add(a: u32, b: u32) -> u32 {
    let (Some(ta), Some(tb)) = (fetch(a), fetch(b)) else {
        return 0;
    };
    ta.add(&tb).map_or(0, store)
}

/// Element-wise broadcast subtraction.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_sub(a: u32, b: u32) -> u32 {
    let (Some(ta), Some(tb)) = (fetch(a), fetch(b)) else {
        return 0;
    };
    ta.sub(&tb).map_or(0, store)
}

/// Element-wise broadcast multiplication.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_mul(a: u32, b: u32) -> u32 {
    let (Some(ta), Some(tb)) = (fetch(a), fetch(b)) else {
        return 0;
    };
    ta.mul(&tb).map_or(0, store)
}

/// Element-wise broadcast division.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_div(a: u32, b: u32) -> u32 {
    let (Some(ta), Some(tb)) = (fetch(a), fetch(b)) else {
        return 0;
    };
    ta.div(&tb).map_or(0, store)
}

/// 2D or batched N-D matrix multiplication.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_matmul(a: u32, b: u32) -> u32 {
    let (Some(ta), Some(tb)) = (fetch(a), fetch(b)) else {
        return 0;
    };
    ta.matmul(&tb).map_or(0, store)
}

// ---------------------------------------------------------------------------
// Element-Wise Math & Neural Activations
// ---------------------------------------------------------------------------

/// Element-wise negation (`-x`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_neg(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.neg().map_or(0, store)
}

/// Element-wise absolute value (`|x|`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_abs(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.abs().map_or(0, store)
}

/// Element-wise exponential (`exp(x)`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_exp(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.exp().map_or(0, store)
}

/// Element-wise natural logarithm (`ln(x)`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_ln(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.ln().map_or(0, store)
}

/// Element-wise square root (`sqrt(x)`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_sqrt(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.sqrt().map_or(0, store)
}

/// Element-wise power (`x^exponent`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_powf(a: u32, exponent: f32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.powf(f64::from(exponent)).map_or(0, store)
}

/// Element-wise ReLU activation (`max(0, x)`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_relu(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.relu().map_or(0, store)
}

fn map_f32_unary(a: u32, f: impl Fn(f32) -> f32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    let Ok(vals) = ta.to_f32_vec() else {
        return 0;
    };
    let out: Vec<f32> = vals.into_iter().map(f).collect();
    Tensor::from_f32(&out, ta.dims().to_vec()).map_or(0, store)
}

/// Element-wise Sigmoid activation (`1 / (1 + exp(-x))`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_sigmoid(a: u32) -> u32 {
    map_f32_unary(a, |x| 1.0 / (1.0 + (-x).exp()))
}

/// Element-wise hyperbolic tangent activation (`tanh(x)`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_tanh(a: u32) -> u32 {
    map_f32_unary(a, f32::tanh)
}

/// Element-wise GELU activation (Hendrycks & Gimpel tanh approximation).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_gelu(a: u32) -> u32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    map_f32_unary(a, |x| {
        let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
        0.5 * x * (1.0 + inner.tanh())
    })
}

/// Element-wise SiLU / Swish activation (`x * sigmoid(x)`).
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_silu(a: u32) -> u32 {
    map_f32_unary(a, |x| x / (1.0 + (-x).exp()))
}

/// Numerically stable Softmax along `axis`.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_softmax(a: u32, axis: usize) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    let res = (|| {
        let max_vals = ta.max_axis(axis, true)?;
        let shifted = ta.sub(&max_vals)?;
        let exps = shifted.exp()?;
        let denom = exps.sum_axis(axis, true)?;
        exps.div(&denom)
    })();
    res.map_or(0, store)
}

/// RMSNorm along the last dimension: `x / sqrt(mean(x^2) + eps) * weight`.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_rms_norm(a: u32, weight: u32, eps: f32) -> u32 {
    let (Some(ta), Some(tw)) = (fetch(a), fetch(weight)) else {
        return 0;
    };
    if ta.rank() == 0 {
        return 0;
    }
    let last_axis = ta.rank() - 1;
    let res = (|| {
        let sq = ta.mul(&ta)?;
        let mean_sq = sq.mean_axis(last_axis, true)?;
        let eps_t = Tensor::full(vec![1], f64::from(eps), DType::F32)?;
        let denom = mean_sq.add(&eps_t)?.sqrt()?;
        ta.div(&denom)?.mul(&tw)
    })();
    res.map_or(0, store)
}

/// LayerNorm along the last dimension: `(x - mean) / sqrt(var + eps) * weight (+ bias)`.
/// Pass `bias = 0` to omit the bias term.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_layer_norm(a: u32, weight: u32, bias: u32, eps: f32) -> u32 {
    let (Some(ta), Some(tw)) = (fetch(a), fetch(weight)) else {
        return 0;
    };
    let tb = if bias == 0 {
        None
    } else {
        let Some(b) = fetch(bias) else {
            return 0;
        };
        Some(b)
    };
    if ta.rank() == 0 {
        return 0;
    }
    let last_axis = ta.rank() - 1;
    let res = (|| {
        let mean = ta.mean_axis(last_axis, true)?;
        let centered = ta.sub(&mean)?;
        let var = centered.mul(&centered)?.mean_axis(last_axis, true)?;
        let eps_t = Tensor::full(vec![1], f64::from(eps), DType::F32)?;
        let normed = centered.div(&var.add(&eps_t)?.sqrt()?)?.mul(&tw)?;
        match tb {
            Some(b) => normed.add(&b),
            None => Ok(normed),
        }
    })();
    res.map_or(0, store)
}

// ---------------------------------------------------------------------------
// Shape & View Operations
// ---------------------------------------------------------------------------

/// Zero-copy transpose of `axis_a` and `axis_b`.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_transpose(a: u32, axis_a: usize, axis_b: usize) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.transpose(axis_a, axis_b).map_or(0, store)
}

/// Tensor reshape.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_reshape(a: u32, shape_ptr: *const u32, rank: usize) -> u32 {
    let (Some(ta), Some(shape)) = (fetch(a), read_shape(shape_ptr, rank)) else {
        return 0;
    };
    ta.reshape(shape).map_or(0, store)
}

/// Inserts a size-1 dimension at `axis`.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_unsqueeze(a: u32, axis: usize) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.unsqueeze(axis).map_or(0, store)
}

/// Removes a size-1 dimension at `axis`.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_squeeze(a: u32, axis: usize) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.squeeze(axis).map_or(0, store)
}

/// Materializes a contiguous copy of a strided view tensor.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_contiguous(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.contiguous().map_or(0, store)
}

// ---------------------------------------------------------------------------
// Reductions (Global & Axis-Aware)
// ---------------------------------------------------------------------------

/// Global sum reduction.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_sum(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.sum().map_or(0, store)
}

/// Sum reduction along `axis`. `keepdim != 0` retains the reduced dimension of size 1.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_sum_axis(a: u32, axis: usize, keepdim: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.sum_axis(axis, keepdim != 0).map_or(0, store)
}

/// Global mean reduction.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_mean(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.mean().map_or(0, store)
}

/// Mean reduction along `axis`. `keepdim != 0` retains the reduced dimension of size 1.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_mean_axis(a: u32, axis: usize, keepdim: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.mean_axis(axis, keepdim != 0).map_or(0, store)
}

/// Global maximum reduction.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_max(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.max().map_or(0, store)
}

/// Maximum reduction along `axis`. `keepdim != 0` retains the reduced dimension of size 1.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_max_axis(a: u32, axis: usize, keepdim: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.max_axis(axis, keepdim != 0).map_or(0, store)
}

/// Global minimum reduction.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_min(a: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.min().map_or(0, store)
}

/// Minimum reduction along `axis`. `keepdim != 0` retains the reduced dimension of size 1.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_min_axis(a: u32, axis: usize, keepdim: u32) -> u32 {
    let Some(ta) = fetch(a) else {
        return 0;
    };
    ta.min_axis(axis, keepdim != 0).map_or(0, store)
}

// ---------------------------------------------------------------------------
// 4-Bit Quantized Linear (`Q4Linear`, ~7.1x weight compression)
// ---------------------------------------------------------------------------

/// Quantizes a 2-D `F32` weight tensor `[out_features, in_features]` into 4-bit blocks.
/// Returns Q4 handle `> 0`, or `0` on error.
#[unsafe(no_mangle)]
pub extern "C" fn as_q4_from_weight(weight_id: u32) -> u32 {
    let Some(weight) = fetch(weight_id) else {
        return 0;
    };
    Q4Linear::from_f32_weight(&weight).map_or(0, store_q4)
}

/// Runs quantized linear projection `x @ W_q^T` for input tensor `x_id`.
#[unsafe(no_mangle)]
pub extern "C" fn as_q4_forward(q4_id: u32, x_id: u32) -> u32 {
    let (Some(layer), Some(x)) = (fetch_q4(q4_id), fetch(x_id)) else {
        return 0;
    };
    layer.forward(&x).map_or(0, store)
}

/// Returns compressed byte footprint (packed nibbles + F16 scales) of `q4_id`.
#[unsafe(no_mangle)]
pub extern "C" fn as_q4_storage_bytes(q4_id: u32) -> usize {
    fetch_q4(q4_id).map_or(0, |l| l.storage_bytes())
}

/// Returns compression ratio (`f32_bytes / q4_bytes`) of `q4_id`.
#[unsafe(no_mangle)]
pub extern "C" fn as_q4_compression_ratio(q4_id: u32) -> f32 {
    fetch_q4(q4_id).map_or(0.0, |l| l.compression_ratio() as f32)
}

/// Releases Q4 quantized layer `q4_id` from the registry.
#[unsafe(no_mangle)]
pub extern "C" fn as_q4_dispose(q4_id: u32) {
    if let Ok(mut reg) = registry().lock() {
        reg.q4_layers.remove(&q4_id);
    }
}

// ---------------------------------------------------------------------------
// Introspection & Memory Management
// ---------------------------------------------------------------------------

/// Returns total element count for tensor `id`.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_numel(id: u32) -> usize {
    fetch(id).map_or(0, |t| t.numel())
}

/// Returns the rank (number of dimensions) for tensor `id`.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_rank(id: u32) -> usize {
    fetch(id).map_or(0, |t| t.rank())
}

/// Copies tensor `id`'s shape dimensions into `out_ptr[0..out_len]`. Returns `0` on success.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_shape(id: u32, out_ptr: *mut u32, out_len: usize) -> i32 {
    let Some(t) = fetch(id) else {
        return -1;
    };
    let dims = t.dims();
    if dims.len() != out_len || (out_len > 0 && out_ptr.is_null()) {
        return -3;
    }
    if out_len > 0 {
        // SAFETY: Caller allocated writable `out_len` u32 elements at `out_ptr`.
        let dst = unsafe { core::slice::from_raw_parts_mut(out_ptr, out_len) };
        for (slot, &d) in dst.iter_mut().zip(dims.iter()) {
            *slot = d as u32;
        }
    }
    0
}

/// Copies tensor `id`'s `f32` values into `out_ptr[0..out_len]`. Returns `0` on success.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_read_f32(id: u32, out_ptr: *mut f32, out_len: usize) -> i32 {
    let Some(t) = fetch(id) else {
        return -1;
    };
    let Ok(vals) = t.to_f32_vec() else {
        return -2;
    };
    if vals.len() != out_len || (out_len > 0 && out_ptr.is_null()) {
        return -3;
    }
    if out_len > 0 {
        // SAFETY: Caller allocated writable `out_len` f32 elements at `out_ptr`.
        let dst = unsafe { core::slice::from_raw_parts_mut(out_ptr, out_len) };
        dst.copy_from_slice(&vals);
    }
    0
}

/// Releases tensor `id` from the registry.
#[unsafe(no_mangle)]
pub extern "C" fn as_tensor_dispose(id: u32) {
    if let Ok(mut reg) = registry().lock() {
        reg.tensors.remove(&id);
    }
}

/// Returns the number of live tensor handles currently allocated in the registry.
#[unsafe(no_mangle)]
pub extern "C" fn as_live_tensor_count() -> usize {
    registry().lock().map_or(0, |reg| reg.tensors.len())
}
