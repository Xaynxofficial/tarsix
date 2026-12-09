//! SGD (with momentum & weight decay), Adam, and AdamW (decoupled weight decay)
//! generic over any [`Backend`] (`CpuBackend`, `MetalBackend`, `CudaBackend`, etc.).

use std::collections::HashMap;

use as_core::{Error, Result};
use as_nn::Param;
use as_tensor::{Backend, CpuBackend, Tensor};

/// Common optimizer contract on any [`Backend`].
pub trait Optimizer<B: Backend = CpuBackend> {
    /// Applies one parameter update step given matched slices of parameters and optional gradients.
    fn step(&mut self, params: &mut [&mut Param<B>], grads: &[Option<&Tensor<B>>]) -> Result<()>;

    /// Returns the current learning rate.
    fn learning_rate(&self) -> f64;

    /// Updates the learning rate (used by LR schedulers).
    fn set_learning_rate(&mut self, lr: f64);
}

/// Stochastic Gradient Descent with optional momentum and L2 weight decay on any [`Backend`].
#[derive(Debug, Clone)]
pub struct Sgd<B: Backend = CpuBackend> {
    lr: f64,
    momentum: f64,
    weight_decay: f64,
    velocities: HashMap<String, Tensor<B>>,
}

impl<B: Backend> Sgd<B> {
    /// Creates a new [`Sgd`] optimizer.
    pub fn new(lr: f64, momentum: f64, weight_decay: f64) -> Self {
        Self {
            lr,
            momentum,
            weight_decay,
            velocities: HashMap::new(),
        }
    }
}

impl<B: Backend> Optimizer<B> for Sgd<B> {
    fn step(&mut self, params: &mut [&mut Param<B>], grads: &[Option<&Tensor<B>>]) -> Result<()> {
        validate_param_grad_len(params.len(), grads.len())?;
        for (param, grad_opt) in params.iter_mut().zip(grads.iter()) {
            let Some(grad) = grad_opt else {
                continue;
            };
            let dtype = param.dtype();
            let backend = param.backend().clone();
            let mut g = (*grad).clone();
            if self.weight_decay != 0.0 {
                let wd = Tensor::full_on(vec![], self.weight_decay, dtype, backend.clone())?;
                g = g.add(&param.data().mul(&wd)?)?;
            }
            let update = if self.momentum != 0.0 {
                let v = if let Some(prev) = self.velocities.get(param.name()) {
                    let mu = Tensor::full_on(vec![], self.momentum, dtype, backend.clone())?;
                    prev.mul(&mu)?.add(&g)?
                } else {
                    g
                };
                self.velocities.insert(param.name().to_owned(), v.clone());
                v
            } else {
                g
            };
            let lr_t = Tensor::full_on(vec![], self.lr, dtype, backend)?;
            let new_data = param.data().sub(&update.mul(&lr_t)?)?;
            param.set_data(new_data);
        }
        Ok(())
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

/// Adaptive Moment Estimation (`Adam`) with bias correction on any [`Backend`].
#[derive(Debug, Clone)]
pub struct Adam<B: Backend = CpuBackend> {
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    step_count: u64,
    m: HashMap<String, Tensor<B>>,
    v: HashMap<String, Tensor<B>>,
}

impl<B: Backend> Adam<B> {
    /// Creates a new [`Adam`] optimizer with standard defaults (`beta1=0.9, beta2=0.999, eps=1e-8`).
    pub fn new(lr: f64) -> Self {
        Self::with_config(lr, 0.9, 0.999, 1e-8, 0.0)
    }

    /// Creates a new [`Adam`] optimizer with explicit hyperparameters.
    pub fn with_config(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            m: HashMap::new(),
            v: HashMap::new(),
        }
    }
}

impl<B: Backend> Optimizer<B> for Adam<B> {
    fn step(&mut self, params: &mut [&mut Param<B>], grads: &[Option<&Tensor<B>>]) -> Result<()> {
        validate_param_grad_len(params.len(), grads.len())?;
        self.step_count += 1;
        let t = self.step_count as i32;
        let bias_corr1 = 1.0 - self.beta1.powi(t);
        let bias_corr2 = 1.0 - self.beta2.powi(t);

        for (param, grad_opt) in params.iter_mut().zip(grads.iter()) {
            let Some(grad) = grad_opt else {
                continue;
            };
            let dtype = param.dtype();
            let backend = param.backend().clone();
            let mut g = (*grad).clone();
            if self.weight_decay != 0.0 {
                let wd = Tensor::full_on(vec![], self.weight_decay, dtype, backend.clone())?;
                g = g.add(&param.data().mul(&wd)?)?;
            }

            let (new_m, new_v) = update_adam_moments(
                &self.m,
                &self.v,
                param.name(),
                &g,
                self.beta1,
                self.beta2,
            )?;

            let m_hat = new_m.div(&Tensor::full_on(vec![], bias_corr1, dtype, backend.clone())?)?;
            let v_hat = new_v.div(&Tensor::full_on(vec![], bias_corr2, dtype, backend.clone())?)?;
            let denom = v_hat
                .sqrt()?
                .add(&Tensor::full_on(vec![], self.eps, dtype, backend.clone())?)?;
            let step_t = m_hat
                .div(&denom)?
                .mul(&Tensor::full_on(vec![], self.lr, dtype, backend)?)?;

            param.set_data(param.data().sub(&step_t)?);
            self.m.insert(param.name().to_owned(), new_m);
            self.v.insert(param.name().to_owned(), new_v);
        }
        Ok(())
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

/// Adam with decoupled weight decay (`AdamW`) on any [`Backend`].
#[derive(Debug, Clone)]
pub struct AdamW<B: Backend = CpuBackend> {
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    step_count: u64,
    m: HashMap<String, Tensor<B>>,
    v: HashMap<String, Tensor<B>>,
}

impl<B: Backend> AdamW<B> {
    /// Creates a new [`AdamW`] optimizer (`beta1=0.9, beta2=0.999, eps=1e-8`).
    pub fn new(lr: f64, weight_decay: f64) -> Self {
        Self::with_config(lr, 0.9, 0.999, 1e-8, weight_decay)
    }

    /// Creates a new [`AdamW`] optimizer with explicit hyperparameters.
    pub fn with_config(lr: f64, beta1: f64, beta2: f64, eps: f64, weight_decay: f64) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            m: HashMap::new(),
            v: HashMap::new(),
        }
    }
}

impl<B: Backend> Optimizer<B> for AdamW<B> {
    fn step(&mut self, params: &mut [&mut Param<B>], grads: &[Option<&Tensor<B>>]) -> Result<()> {
        validate_param_grad_len(params.len(), grads.len())?;
        self.step_count += 1;
        let t = self.step_count as i32;
        let bias_corr1 = 1.0 - self.beta1.powi(t);
        let bias_corr2 = 1.0 - self.beta2.powi(t);

        for (param, grad_opt) in params.iter_mut().zip(grads.iter()) {
            let Some(grad) = grad_opt else {
                continue;
            };
            let dtype = param.dtype();
            let backend = param.backend().clone();

            // Decoupled weight decay: p = p * (1 - lr * wd)
            let decayed = if self.weight_decay != 0.0 {
                let factor = Tensor::full_on(
                    vec![],
                    1.0 - self.lr * self.weight_decay,
                    dtype,
                    backend.clone(),
                )?;
                param.data().mul(&factor)?
            } else {
                param.data().clone()
            };

            let (new_m, new_v) = update_adam_moments(
                &self.m,
                &self.v,
                param.name(),
                grad,
                self.beta1,
                self.beta2,
            )?;

            let m_hat = new_m.div(&Tensor::full_on(vec![], bias_corr1, dtype, backend.clone())?)?;
            let v_hat = new_v.div(&Tensor::full_on(vec![], bias_corr2, dtype, backend.clone())?)?;
            let denom = v_hat
                .sqrt()?
                .add(&Tensor::full_on(vec![], self.eps, dtype, backend.clone())?)?;
            let step_t = m_hat
                .div(&denom)?
                .mul(&Tensor::full_on(vec![], self.lr, dtype, backend)?)?;

            param.set_data(decayed.sub(&step_t)?);
            self.m.insert(param.name().to_owned(), new_m);
            self.v.insert(param.name().to_owned(), new_v);
        }
        Ok(())
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }
}

fn update_adam_moments<B: Backend>(
    m_map: &HashMap<String, Tensor<B>>,
    v_map: &HashMap<String, Tensor<B>>,
    name: &str,
    g: &Tensor<B>,
    beta1: f64,
    beta2: f64,
) -> Result<(Tensor<B>, Tensor<B>)> {
    let dtype = g.dtype();
    let backend = g.backend().clone();
    let b1 = Tensor::full_on(vec![], beta1, dtype, backend.clone())?;
    let one_m_b1 = Tensor::full_on(vec![], 1.0 - beta1, dtype, backend.clone())?;
    let b2 = Tensor::full_on(vec![], beta2, dtype, backend.clone())?;
    let one_m_b2 = Tensor::full_on(vec![], 1.0 - beta2, dtype, backend.clone())?;

    let prev_m = match m_map.get(name) {
        Some(t) => t.clone(),
        None => Tensor::zeros_on(g.dims().to_vec(), dtype, backend.clone())?,
    };
    let prev_v = match v_map.get(name) {
        Some(t) => t.clone(),
        None => Tensor::zeros_on(g.dims().to_vec(), dtype, backend)?,
    };

    let new_m = prev_m.mul(&b1)?.add(&g.mul(&one_m_b1)?)?;
    let g_sq = g.mul(g)?;
    let new_v = prev_v.mul(&b2)?.add(&g_sq.mul(&one_m_b2)?)?;
    Ok((new_m, new_v))
}

fn validate_param_grad_len(p_len: usize, g_len: usize) -> Result<()> {
    if p_len != g_len {
        return Err(Error::BufferLengthMismatch {
            expected: p_len,
            actual: g_len,
        });
    }
    Ok(())
}
