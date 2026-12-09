//! End-to-end neural network training on Apple Silicon `MetalBackend` using
//! backend-generic `Linear<B>`, `gelu`, `cross_entropy_loss`, `clip_grad_norm`,
//! and `AdamW<B>`, verified against `CpuBackend`.

use as_autograd::Tape;
use as_core::DType;
use as_metal::MetalBackend;
use as_nn::{Embedding, Linear, Module, Rng, TransformerBlock, cross_entropy_loss, gelu};
use as_optim::{AdamW, Optimizer, clip_grad_norm};
use as_tensor::{Backend, CpuBackend, Tensor};

fn train_xor_on<B: Backend>(backend: B, steps: usize) -> (f32, f32, usize) {
    let mut rng = Rng::from_seed(42);
    let mut fc1 = Linear::new_on("fc1", 2, 16, true, DType::F32, &mut rng, backend.clone()).unwrap();
    let mut fc2 = Linear::new_on("fc2", 16, 2, true, DType::F32, &mut rng, backend.clone()).unwrap();
    let mut optim = AdamW::<B>::new(0.05, 1e-4);

    let x_data = [0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let targets = [0usize, 1, 1, 0];
    let x_tensor = Tensor::from_f32_on(&x_data, vec![4, 2], backend).unwrap();

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for step in 0..steps {
        let mut tape = Tape::<B>::new();
        let vx = tape.var(x_tensor.clone(), false);
        let (h1, mut pvars) = fc1.forward(&mut tape, vx).unwrap();
        let act = gelu(&mut tape, h1).unwrap();
        let (logits, p2) = fc2.forward(&mut tape, act).unwrap();
        pvars.extend(p2);

        let loss = cross_entropy_loss(&mut tape, logits, &targets).unwrap();
        let loss_val = tape.value(loss).unwrap().to_f32_vec().unwrap()[0];
        if step == 0 {
            initial_loss = loss_val;
        }
        final_loss = loss_val;

        let grads = tape.backward(loss).unwrap();
        let mut g_tensors: Vec<Tensor<B>> = pvars
            .iter()
            .map(|&v| grads.get(v).unwrap().clone())
            .collect();
        let _ = clip_grad_norm(&mut g_tensors, 5.0).unwrap();
        let g_refs: Vec<Option<&Tensor<B>>> = g_tensors.iter().map(Some).collect();

        let mut params = fc1.parameters_mut();
        params.extend(fc2.parameters_mut());
        optim.step(&mut params, &g_refs).unwrap();
    }

    // Evaluate accuracy on trained model
    let mut eval_tape = Tape::<B>::new();
    eval_tape.set_grad_enabled(false);
    let vx = eval_tape.var(x_tensor, false);
    let (h1, _) = fc1.forward(&mut eval_tape, vx).unwrap();
    let act = gelu(&mut eval_tape, h1).unwrap();
    let (logits, _) = fc2.forward(&mut eval_tape, act).unwrap();
    let vals = eval_tape.value(logits).unwrap().to_f32_vec().unwrap();

    let mut correct = 0usize;
    for (row, &tgt) in targets.iter().enumerate() {
        let pred = usize::from(vals[row * 2 + 1] > vals[row * 2]);
        if pred == tgt {
            correct += 1;
        }
    }

    (initial_loss, final_loss, correct)
}

#[test]
fn metal_gpu_end_to_end_mlp_training_matches_cpu() {
    let Ok(metal) = MetalBackend::new() else {
        // Non-macOS or headless host without Metal GPU.
        return;
    };

    let (cpu_init, cpu_final, cpu_correct) = train_xor_on(CpuBackend::new(), 80);
    let (gpu_init, gpu_final, gpu_correct) = train_xor_on(metal, 80);

    println!(
        "CPU XOR training: loss {cpu_init:.4} -> {cpu_final:.4} ({cpu_correct}/4)\n\
         Metal GPU XOR training: loss {gpu_init:.4} -> {gpu_final:.4} ({gpu_correct}/4)"
    );

    assert_eq!(cpu_correct, 4, "CPU XOR should reach 4/4 accuracy");
    assert_eq!(gpu_correct, 4, "Metal GPU XOR should reach 4/4 accuracy");
    assert!(
        gpu_final < 0.05,
        "Metal GPU training should converge cleanly, got final_loss={gpu_final}"
    );
    assert!(
        (cpu_final - gpu_final).abs() < 1e-2,
        "Metal GPU final loss ({gpu_final}) diverged from CPU reference ({cpu_final})"
    );
}

#[test]
fn metal_gpu_trains_causal_transformer_language_model() {
    let Ok(metal) = MetalBackend::new() else {
        return;
    };

    // Train a real Causal Transformer LM end-to-end on Apple Silicon Metal GPU:
    // Embedding<MetalBackend> + PosEmb + TransformerBlock<MetalBackend> + Linear<MetalBackend> + AdamW<MetalBackend>
    let seq: Vec<usize> = "tarsix gpu transformer".bytes().map(|b| (b % 32) as usize).collect();
    let vocab_size = 32usize;
    let embed_dim = 32usize;
    let t_len = seq.len() - 1;
    let inp = &seq[..t_len];
    let tgt = &seq[1..];
    let positions: Vec<usize> = (0..t_len).collect();

    let mut rng = Rng::from_seed(7);
    let mut tok_emb =
        Embedding::new_on("tok", vocab_size, embed_dim, DType::F32, &mut rng, metal.clone())
            .unwrap();
    let mut pos_emb =
        Embedding::new_on("pos", 64, embed_dim, DType::F32, &mut rng, metal.clone()).unwrap();
    let mut block = TransformerBlock::new_on(
        "blk0",
        embed_dim,
        4,
        64,
        DType::F32,
        &mut rng,
        metal.clone(),
    )
    .unwrap();
    let mut lm_head = Linear::new_on(
        "lm_head",
        embed_dim,
        vocab_size,
        true,
        DType::F32,
        &mut rng,
        metal,
    )
    .unwrap();
    let mut optim = AdamW::<MetalBackend>::new(0.03, 1e-4);

    let mut init_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let steps = 40usize;

    for step in 0..steps {
        let mut tape = Tape::<MetalBackend>::new();
        let (h_tok, mut pvars) = tok_emb.forward(&mut tape, inp, 1, t_len).unwrap();
        let (h_pos, p_pos) = pos_emb.forward(&mut tape, &positions, 1, t_len).unwrap();
        pvars.extend(p_pos);
        let h_in = tape.add(h_tok, h_pos).unwrap();
        let (h_blk, p_blk) = block.forward(&mut tape, h_in, true).unwrap();
        pvars.extend(p_blk);
        let (logits_3d, p_head) = lm_head.forward(&mut tape, h_blk).unwrap();
        pvars.extend(p_head);
        let logits_2d = tape.reshape(logits_3d, vec![t_len, vocab_size]).unwrap();

        let loss = cross_entropy_loss(&mut tape, logits_2d, tgt).unwrap();
        let loss_val = tape.value(loss).unwrap().to_f32_vec().unwrap()[0];
        if step == 0 {
            init_loss = loss_val;
        }
        final_loss = loss_val;

        let grads = tape.backward(loss).unwrap();
        let mut g_tensors: Vec<Tensor<MetalBackend>> = pvars
            .iter()
            .map(|&v| grads.get(v).unwrap().clone())
            .collect();
        let _ = clip_grad_norm(&mut g_tensors, 2.0).unwrap();
        let g_refs: Vec<Option<&Tensor<MetalBackend>>> = g_tensors.iter().map(Some).collect();

        let mut params = tok_emb.parameters_mut();
        params.extend(pos_emb.parameters_mut());
        params.extend(block.parameters_mut());
        params.extend(lm_head.parameters_mut());
        optim.step(&mut params, &g_refs).unwrap();
    }

    println!("Metal GPU Causal Transformer LM ({steps} steps): loss {init_loss:.4} -> {final_loss:.4}");
    assert!(
        final_loss < 0.15,
        "Metal GPU Causal Transformer LM failed to converge: {init_loss:.4} -> {final_loss:.4}"
    );
}
