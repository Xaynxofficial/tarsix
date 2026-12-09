//! Tarsix Legal MoE Causal Transformer (`train-legal` & `ask-legal`).
//!
//! Real multi-layer Causal Transformer + Sparse Mixture-of-Experts (`MoeLayer`)
//! trained from scratch on an international English legal corpus using:
//! - Deterministic word+punctuation vocabulary persisted alongside `.asck` weights
//! - Multi-layer `TransformerBlock` + `RmsNorm` + Top-2 `MoeLayer` with Switch aux loss
//! - `AdamW` + `CosineAnnealingLr` + global L2 gradient clipping
//! - Checksum-verified `.asck` checkpointing and `.png` training loss chart

use std::collections::HashMap;
use std::fs;
use std::time::Instant;

use as_autograd::{Tape, VarId};
use as_core::{DType, Error, MemoryLimits, Result};
use as_nn::{
    Embedding, Linear, MoeConfig, MoeLayer, Module, Param, RmsNorm, Rng, TransformerBlock,
    cross_entropy_loss,
};
use as_optim::{AdamW, CosineAnnealingLr, LrScheduler, Optimizer, clip_grad_norm};
use as_tensor::{CpuBackend, Tensor};
use as_train::{
    EpochMetrics, MetricsTracker, inspect_checkpoint_shapes, load_checkpoint, render_training_png,
    save_checkpoint,
};

const PAD_ID: usize = 0;
const BOS_ID: usize = 1;
const EOS_ID: usize = 2;
const UNK_ID: usize = 3;

const EMBED_DIM: usize = 128;
const NUM_HEADS: usize = 4;
const FF_HIDDEN: usize = 256;
const NUM_LAYERS: usize = 3;
const NUM_EXPERTS: usize = 4;
const TOP_K: usize = 2;
const MAX_SEQ_LEN: usize = 128;

/// Deterministic word + punctuation tokenizer persisted as a line-delimited `.vocab` file.
pub(crate) struct LegalTokenizer {
    id_to_tok: Vec<String>,
    tok_to_id: HashMap<String, usize>,
}

impl LegalTokenizer {
    /// Builds a vocabulary directly from raw training entries.
    pub(crate) fn from_corpus(entries: &[String]) -> Self {
        let mut id_to_tok = vec![
            "<pad>".to_owned(),
            "<bos>".to_owned(),
            "<eos>".to_owned(),
            "<unk>".to_owned(),
        ];
        let mut tok_to_id = HashMap::new();
        for (idx, t) in id_to_tok.iter().enumerate() {
            tok_to_id.insert(t.clone(), idx);
        }

        for entry in entries {
            for tok in split_tokens(entry) {
                if !tok_to_id.contains_key(&tok) {
                    let id = id_to_tok.len();
                    tok_to_id.insert(tok.clone(), id);
                    id_to_tok.push(tok);
                }
            }
        }
        Self {
            id_to_tok,
            tok_to_id,
        }
    }

    /// Serializes vocabulary to a UTF-8 file (one token per line, `\n` escaped as `<nl>`).
    pub(crate) fn save(&self, path: &str) -> Result<()> {
        let mut buf = String::new();
        for tok in &self.id_to_tok {
            if tok == "\n" {
                buf.push_str("<nl>\n");
            } else {
                buf.push_str(tok);
                buf.push('\n');
            }
        }
        fs::write(path, buf).map_err(|e| Error::InvalidArgument {
            context: "LegalTokenizer::save",
            reason: format!("failed to write `{path}`: {e}"),
        })
    }

    /// Loads vocabulary from a `.vocab` file.
    pub(crate) fn load(path: &str) -> Result<Self> {
        let raw = fs::read_to_string(path).map_err(|e| Error::InvalidArgument {
            context: "LegalTokenizer::load",
            reason: format!("failed to read `{path}`: {e}"),
        })?;
        let mut id_to_tok = Vec::new();
        let mut tok_to_id = HashMap::new();
        for line in raw.lines() {
            let tok = if line == "<nl>" {
                "\n".to_owned()
            } else {
                line.to_owned()
            };
            let id = id_to_tok.len();
            tok_to_id.insert(tok.clone(), id);
            id_to_tok.push(tok);
        }
        if id_to_tok.len() < 4 {
            return Err(Error::InvalidArgument {
                context: "LegalTokenizer::load",
                reason: "vocabulary file is corrupted or empty".to_owned(),
            });
        }
        Ok(Self {
            id_to_tok,
            tok_to_id,
        })
    }

    /// Vocabulary size.
    pub(crate) fn vocab_size(&self) -> usize {
        self.id_to_tok.len()
    }

    /// Encodes text into token IDs (optionally wrapping with `<bos>` and `<eos>`).
    pub(crate) fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<usize> {
        let mut ids = Vec::new();
        if add_bos {
            ids.push(BOS_ID);
        }
        for tok in split_tokens(text) {
            let id = self.tok_to_id.get(&tok).copied().unwrap_or(UNK_ID);
            ids.push(id);
        }
        if add_eos {
            ids.push(EOS_ID);
        }
        ids
    }

    /// Decodes a sequence of token IDs back into readable English legal prose.
    pub(crate) fn decode(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        for &id in ids {
            if id == PAD_ID || id == BOS_ID || id == EOS_ID {
                continue;
            }
            let tok = self
                .id_to_tok
                .get(id)
                .map_or("<unk>", String::as_str);
            if tok == "\n" {
                out.push('\n');
            } else if matches!(tok, "." | "," | ";" | ":" | "?" | "!" | ")" | "'") {
                out.push_str(tok);
            } else {
                let needs_space = !out.is_empty()
                    && !out.ends_with('\n')
                    && !out.ends_with('(')
                    && !out.ends_with('\'');
                if needs_space {
                    out.push(' ');
                }
                out.push_str(tok);
            }
        }
        out
    }
}

fn split_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch == '\n' {
            if !cur.is_empty() {
                tokens.push(core::mem::take(&mut cur));
            }
            tokens.push("\n".to_owned());
        } else if ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(core::mem::take(&mut cur));
            }
        } else if matches!(ch, '.' | ',' | ';' | ':' | '?' | '!' | '(' | ')') {
            if !cur.is_empty() {
                tokens.push(core::mem::take(&mut cur));
            }
            tokens.push(ch.to_string());
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Multi-layer Sparse-MoE Causal Transformer Language Model for Legal Q&A.
struct LegalMoETransformer {
    tok_emb: Embedding<CpuBackend>,
    pos_emb: Embedding<CpuBackend>,
    blocks: Vec<TransformerBlock<CpuBackend>>,
    moe_norm: RmsNorm<CpuBackend>,
    moe: MoeLayer<CpuBackend>,
    final_norm: RmsNorm<CpuBackend>,
    lm_head: Linear<CpuBackend>,
    vocab_size: usize,
}

impl LegalMoETransformer {
    fn new(vocab_size: usize, seed: u64) -> Result<Self> {
        let mut rng = Rng::from_seed(seed);
        let tok_emb = Embedding::new("tok_emb", vocab_size, EMBED_DIM, DType::F32, &mut rng)?;
        let pos_emb = Embedding::new("pos_emb", MAX_SEQ_LEN, EMBED_DIM, DType::F32, &mut rng)?;
        let mut blocks = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            blocks.push(TransformerBlock::new(
                &format!("blk{i}"),
                EMBED_DIM,
                NUM_HEADS,
                FF_HIDDEN,
                DType::F32,
                &mut rng,
            )?);
        }
        let moe_norm = RmsNorm::new("moe_norm", EMBED_DIM, 1e-5, DType::F32)?;
        let moe = MoeLayer::new(
            "moe",
            MoeConfig {
                embed_dim: EMBED_DIM,
                hidden_dim: FF_HIDDEN,
                num_experts: NUM_EXPERTS,
                top_k: TOP_K,
                aux_loss_coef: 0.01,
            },
            DType::F32,
            &mut rng,
        )?;
        let final_norm = RmsNorm::new("final_norm", EMBED_DIM, 1e-5, DType::F32)?;
        let lm_head = Linear::new("lm_head", EMBED_DIM, vocab_size, true, DType::F32, &mut rng)?;
        Ok(Self {
            tok_emb,
            pos_emb,
            blocks,
            moe_norm,
            moe,
            final_norm,
            lm_head,
            vocab_size,
        })
    }

    fn forward(
        &self,
        tape: &mut Tape,
        input_ids: &[usize],
    ) -> Result<(VarId, VarId, Vec<VarId>, Vec<usize>)> {
        let t_len = input_ids.len();
        let positions: Vec<usize> = (0..t_len).collect();

        let (h_tok, mut pvars) = self.tok_emb.forward(tape, input_ids, 1, t_len)?;
        let (h_pos, p_pos) = self.pos_emb.forward(tape, &positions, 1, t_len)?;
        pvars.extend(p_pos);
        let mut h = tape.add(h_tok, h_pos)?;

        for blk in &self.blocks {
            let (h_next, p_blk) = blk.forward(tape, h, true)?;
            pvars.extend(p_blk);
            h = h_next;
        }

        let (h_mn, p_mn) = self.moe_norm.forward(tape, h)?;
        pvars.extend(p_mn);
        let moe_out = self.moe.forward(tape, h_mn)?;
        pvars.extend(moe_out.param_vars);
        h = tape.add(h, moe_out.out)?;

        let (h_fn, p_fn) = self.final_norm.forward(tape, h)?;
        pvars.extend(p_fn);
        let (logits_3d, p_head) = self.lm_head.forward(tape, h_fn)?;
        pvars.extend(p_head);
        let logits_2d = tape.reshape(logits_3d, vec![t_len, self.vocab_size])?;

        Ok((logits_2d, moe_out.aux_loss, pvars, moe_out.expert_counts))
    }

    fn parameters(&self) -> Vec<&Param> {
        let mut p = self.tok_emb.parameters();
        p.extend(self.pos_emb.parameters());
        for blk in &self.blocks {
            p.extend(blk.parameters());
        }
        p.extend(self.moe_norm.parameters());
        p.extend(self.moe.parameters());
        p.extend(self.final_norm.parameters());
        p.extend(self.lm_head.parameters());
        p
    }

    fn parameters_mut(&mut self) -> Vec<&mut Param> {
        let mut p = self.tok_emb.parameters_mut();
        p.extend(self.pos_emb.parameters_mut());
        for blk in &mut self.blocks {
            p.extend(blk.parameters_mut());
        }
        p.extend(self.moe_norm.parameters_mut());
        p.extend(self.moe.parameters_mut());
        p.extend(self.final_norm.parameters_mut());
        p.extend(self.lm_head.parameters_mut());
        p
    }

    fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.data().numel()).sum()
    }
}

fn parse_qa_corpus(path: &str) -> Result<Vec<String>> {
    let raw = fs::read_to_string(path).map_err(|e| Error::InvalidArgument {
        context: "train-legal",
        reason: format!("failed to read corpus `{path}`: {e}"),
    })?;
    let mut entries = Vec::new();
    for block in raw.split("\n\n") {
        let trimmed = block.trim();
        if !trimmed.is_empty() {
            entries.push(trimmed.to_owned());
        }
    }
    if entries.is_empty() {
        return Err(Error::InvalidArgument {
            context: "train-legal",
            reason: "corpus contains no Q&A entries".to_owned(),
        });
    }
    Ok(entries)
}

fn sidecar_path(ckpt_path: &str, ext: &str) -> String {
    if let Some(stem) = ckpt_path.strip_suffix(".asck") {
        format!("{stem}.{ext}")
    } else {
        format!("{ckpt_path}.{ext}")
    }
}

/// Trains a real Sparse-MoE Causal Transformer Legal Language Model from scratch.
pub(crate) fn cmd_train_legal(corpus_path: &str, out_path: &str, epochs: usize) -> Result<()> {
    let entries = parse_qa_corpus(corpus_path)?;
    let tokenizer = LegalTokenizer::from_corpus(&entries);
    let vocab_size = tokenizer.vocab_size();

    let mut sequences: Vec<Vec<usize>> = Vec::with_capacity(entries.len());
    let mut total_tokens = 0usize;
    for entry in &entries {
        let mut ids = tokenizer.encode(entry, true, true);
        if ids.len() > MAX_SEQ_LEN {
            ids.truncate(MAX_SEQ_LEN);
        }
        total_tokens += ids.len();
        sequences.push(ids);
    }

    let mut model = LegalMoETransformer::new(vocab_size, 2026)?;
    let num_params = model.num_parameters();
    let total_steps = epochs.max(1) * sequences.len();
    let mut optim = AdamW::new(0.002, 1e-4);
    let sched = CosineAnnealingLr {
        initial_lr: 0.002,
        min_lr: 0.0002,
        warmup_steps: (total_steps / 10).max(1),
        total_steps,
    };
    let mut tracker = MetricsTracker::new();
    let mut shuffle_rng = Rng::from_seed(999);
    let mut order: Vec<usize> = (0..sequences.len()).collect();

    println!(
        "Training Tarsix Legal MoE-Transformer from scratch\n\
         \x20 Corpus     : `{corpus_path}` ({} legal Q&A entries, {total_tokens} tokens, vocab={vocab_size})\n\
         \x20 Arch       : {NUM_LAYERS}x TransformerBlock(d={EMBED_DIM}, h={NUM_HEADS}, ff={FF_HIDDEN}) + Sparse MoE({NUM_EXPERTS} experts, top-{TOP_K})\n\
         \x20 Parameters : {} ({:.2}M trainable FP32 params)\n\
         \x20 Schedule   : {epochs} epochs ({total_steps} steps), AdamW + CosineAnnealingLr + grad clip",
        entries.len(),
        num_params,
        (num_params as f64) / 1_000_000.0
    );

    let t0 = Instant::now();
    let mut global_step = 0usize;

    for epoch in 0..epochs {
        shuffle_rng.shuffle(&mut order);
        let mut epoch_loss = 0.0f64;
        let mut epoch_experts = [0usize; NUM_EXPERTS];

        for &idx in &order {
            let seq = match sequences.get(idx) {
                Some(s) if s.len() >= 2 => s,
                _ => continue,
            };
            let inp = &seq[..seq.len() - 1];
            let tgt = &seq[1..];

            let mut tape = Tape::new();
            let (logits_2d, aux_loss, pvars, e_counts) = model.forward(&mut tape, inp)?;
            for (slot, &c) in epoch_experts.iter_mut().zip(e_counts.iter()) {
                *slot += c;
            }
            let ce_loss = cross_entropy_loss(&mut tape, logits_2d, tgt)?;
            let total_loss = tape.add(ce_loss, aux_loss)?;
            epoch_loss +=
                f64::from(tape.value(ce_loss)?.to_f32_vec()?.first().copied().unwrap_or(0.0));

            let grads = tape.backward(total_loss)?;
            let mut g_tensors = Vec::with_capacity(pvars.len());
            for &v in &pvars {
                let g = grads.get(v).cloned().ok_or(Error::InternalInvariant {
                    message: "missing gradient in train-legal",
                })?;
                g_tensors.push(g);
            }
            let grad_norm = clip_grad_norm(&mut g_tensors, 1.0)?;
            if !grad_norm.is_finite() {
                global_step += 1;
                continue;
            }
            let g_refs: Vec<Option<&Tensor>> = g_tensors.iter().map(Some).collect();

            optim.set_learning_rate(sched.lr_at(global_step));
            let mut params = model.parameters_mut();
            optim.step(&mut params, &g_refs)?;
            global_step += 1;
        }

        let mean_loss = epoch_loss / (sequences.len().max(1) as f64);
        let ppl = mean_loss.min(20.0).exp();
        tracker.record(EpochMetrics {
            epoch,
            train_loss: mean_loss,
            val_loss: None,
            val_accuracy: None,
        });

        if epoch == 0 || (epoch + 1) % (epochs / 5).max(1) == 0 || epoch + 1 == epochs {
            println!(
                "  epoch {:>3}/{epochs} | ce_loss = {mean_loss:.4} | ppl = {ppl:>6.2} | lr = {:.5} | experts = {:?} | {:.1}s",
                epoch + 1,
                optim.learning_rate(),
                epoch_experts,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Save verified ASCK checkpoint, vocabulary, and PNG loss chart
    let ckpt_bytes = save_checkpoint(&model.parameters())?;
    fs::write(out_path, &ckpt_bytes).map_err(|e| Error::InvalidArgument {
        context: "train-legal",
        reason: format!("failed to write `{out_path}`: {e}"),
    })?;

    let vocab_path = sidecar_path(out_path, "vocab");
    tokenizer.save(&vocab_path)?;

    let png_path = sidecar_path(out_path, "png");
    let png = render_training_png("Tarsix Legal MoE-Transformer Training", tracker.history())?;
    fs::write(&png_path, png).map_err(|e| Error::InvalidArgument {
        context: "train-legal",
        reason: format!("failed to write `{png_path}`: {e}"),
    })?;

    println!(
        "\nTraining complete in {:.1}s!\n\
         \x20 Checkpoint : `{out_path}` ({:.2} MiB, FNV-1a verified)\n\
         \x20 Vocabulary : `{vocab_path}` ({vocab_size} tokens)\n\
         \x20 Loss Chart : `{png_path}`",
        t0.elapsed().as_secs_f64(),
        (ckpt_bytes.len() as f64) / (1024.0 * 1024.0)
    );
    Ok(())
}

/// Loads a trained Legal MoE-Transformer checkpoint and answers a legal question autoregressively.
pub(crate) fn cmd_ask_legal(ckpt_path: &str, question: &str, max_tokens: usize) -> Result<()> {
    let vocab_path = sidecar_path(ckpt_path, "vocab");
    let tokenizer = LegalTokenizer::load(&vocab_path)?;
    let bytes = fs::read(ckpt_path).map_err(|e| Error::InvalidArgument {
        context: "ask-legal",
        reason: format!("failed to read `{ckpt_path}`: {e}"),
    })?;

    let specs = inspect_checkpoint_shapes(&bytes, MemoryLimits::default())?;
    let (emb_shape, _) = specs.get("tok_emb.weight").ok_or_else(|| Error::InvalidArgument {
        context: "ask-legal",
        reason: "checkpoint missing `tok_emb.weight`".to_owned(),
    })?;
    let vocab_size = emb_shape.dim(0)?;
    if vocab_size != tokenizer.vocab_size() {
        return Err(Error::InvalidArgument {
            context: "ask-legal",
            reason: format!(
                "checkpoint vocab ({vocab_size}) != vocab file ({})",
                tokenizer.vocab_size()
            ),
        });
    }

    let mut model = LegalMoETransformer::new(vocab_size, 0)?;
    {
        let mut params = model.parameters_mut();
        load_checkpoint(&bytes, &mut params, MemoryLimits::default())?;
    }

    let prompt = format!("Q: {}\nA:", question.trim());
    let mut ids = tokenizer.encode(&prompt, true, false);
    let prompt_len = ids.len();

    for _ in 0..max_tokens {
        if ids.len() >= MAX_SEQ_LEN {
            break;
        }
        let mut tape = Tape::new();
        tape.set_grad_enabled(false);
        let (logits_2d, _, _, _) = model.forward(&mut tape, &ids)?;
        let all = tape.value(logits_2d)?.to_f32_vec()?;
        let last_start = (ids.len() - 1) * vocab_size;
        let last_slice = all.get(last_start..last_start + vocab_size).unwrap_or(&[]);

        let mut best_id = EOS_ID;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &v) in last_slice.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = idx;
            }
        }
        if best_id == EOS_ID {
            break;
        }
        ids.push(best_id);
    }

    let answer_ids = ids.get(prompt_len..).unwrap_or(&[]);
    let answer = tokenizer.decode(answer_ids);
    println!("Question: {question}");
    println!("Tarsix Legal AI: {}", answer.trim());
    Ok(())
}
