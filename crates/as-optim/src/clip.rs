//! Gradient norm and value clipping utilities for training stability on any [`Backend`].

use as_core::{DType, Error, Result};
use as_tensor::{Backend, Tensor};

/// Clips the global L2 norm of `grads` in place to at most `max_norm` on any [`Backend`].
///
/// Returns the pre-clipping global L2 norm.
pub fn clip_grad_norm<B: Backend>(grads: &mut [Tensor<B>], max_norm: f64) -> Result<f64> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err(Error::InvalidArgument {
            context: "clip_grad_norm",
            reason: "max_norm must be finite and positive".to_owned(),
        });
    }
    let mut total_sq = 0.0f64;
    for g in grads.iter() {
        let sq = g.mul(g)?.sum()?;
        let val = match sq.dtype() {
            DType::F32 => f64::from(sq.to_f32_vec()?.first().copied().unwrap_or(0.0)),
            DType::F64 => sq.to_f64_vec()?.first().copied().unwrap_or(0.0),
            _ => {
                let f64_t = sq.to_dtype(DType::F64)?;
                f64_t.to_f64_vec()?.first().copied().unwrap_or(0.0)
            }
        };
        total_sq += val;
    }
    let total_norm = total_sq.sqrt();
    if total_norm > max_norm {
        let scale = max_norm / (total_norm + 1e-12);
        for g in grads.iter_mut() {
            let s = Tensor::full_on(vec![], scale, g.dtype(), g.backend().clone())?;
            *g = g.mul(&s)?;
        }
    }
    Ok(total_norm)
}

/// Clips every element of `grad` into `[-max_abs, max_abs]` on any [`Backend`].
pub fn clip_grad_value<B: Backend>(grad: &Tensor<B>, max_abs: f64) -> Result<Tensor<B>> {
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return Err(Error::InvalidArgument {
            context: "clip_grad_value",
            reason: "max_abs must be finite and positive".to_owned(),
        });
    }
    let backend = grad.backend().clone();
    match grad.dtype() {
        DType::F32 => {
            let lim = max_abs as f32;
            let vals: Vec<f32> = grad
                .to_f32_vec()?
                .into_iter()
                .map(|x| x.clamp(-lim, lim))
                .collect();
            Tensor::from_f32_on(&vals, grad.dims().to_vec(), backend)
        }
        DType::F64 => {
            let vals: Vec<f64> = grad
                .to_f64_vec()?
                .into_iter()
                .map(|x| x.clamp(-max_abs, max_abs))
                .collect();
            Tensor::from_f64_on(&vals, grad.dims().to_vec(), backend)
        }
        dtype => Err(Error::UnsupportedDType {
            op: "clip_grad_value",
            dtype,
        }),
    }
}
