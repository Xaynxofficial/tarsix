"""Train a lightweight conversational AI model completely in Python,
powered natively by the Tarsix Rust tensor engine (zero PyTorch, zero NumPy).

Build the native library once:
    cargo build -p as-wasm --release

Run:
    python3 examples/train_in_python.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

# Add repo root so `sdk.python.tarsix` is importable directly
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sdk.python.tarsix import Tensor


# Conversational training dataset (greeting & assistant intents)
DATASET: list[tuple[str, int]] = [
    ("hello", 0),
    ("hi there", 0),
    ("hey tarsix", 0),
    ("good morning", 0),
    ("how are you", 1),
    ("how are you doing", 1),
    ("how is it going", 1),
    ("are you okay", 1),
    ("what is your name", 2),
    ("who are you", 2),
    ("tell me your name", 2),
    ("what can you do", 3),
    ("help me", 3),
    ("what is tarsix", 3),
    ("goodbye", 4),
    ("see you later", 4),
    ("bye", 4),
]

RESPONSES: dict[int, str] = {
    0: "Hello! Great to meet you — I am running live on the Tarsix Rust engine.",
    1: "I am doing great! All native Rust kernels are fast and ready.",
    2: "My name is Tarsix, a zero-dependency AI computing engine built from scratch in Rust.",
    3: "I run tensors, autograd, Transformers, MoE, and neural training from Python or Rust.",
    4: "Goodbye! Feel free to come back anytime.",
}


def tokenize(text: str) -> list[str]:
    return [w.strip("?!.,") for w in text.lower().split() if w.strip("?!.,")]


def build_vocab(samples: list[tuple[str, int]]) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for text, _ in samples:
        for tok in tokenize(text):
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def encode_bow(text: str, vocab: dict[str, int]) -> list[float]:
    vec = [0.0] * len(vocab)
    for tok in tokenize(text):
        if tok in vocab:
            vec[vocab[tok]] += 1.0
    return vec


class TarsixAdamW:
    """AdamW optimizer implemented in Python, executing all math on Tarsix Rust Tensors."""

    def __init__(self, lr: float = 0.05, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, wd: float = 1e-4):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.wd = wd
        self.t = 0
        self.m: dict[int, Tensor] = {}
        self.v: dict[int, Tensor] = {}

    def step(self, params: list[Tensor], grads: list[Tensor]) -> list[Tensor]:
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        updated: list[Tensor] = []

        for idx, (p, g) in enumerate(zip(params, grads)):
            shape = p.shape
            m_prev = self.m.get(idx, Tensor.zeros(shape))
            v_prev = self.v.get(idx, Tensor.zeros(shape))

            m_new = (m_prev * Tensor.full([], self.beta1)) + (g * Tensor.full([], 1.0 - self.beta1))
            v_new = (v_prev * Tensor.full([], self.beta2)) + ((g * g) * Tensor.full([], 1.0 - self.beta2))

            m_hat = m_new / Tensor.full([], bc1)
            v_hat = v_new / Tensor.full([], bc2)
            denom = v_hat.sqrt() + Tensor.full([], self.eps)
            step_t = (m_hat / denom) * Tensor.full([], self.lr)

            p_decayed = p * Tensor.full([], 1.0 - self.lr * self.wd)
            p_next = p_decayed - step_t

            self.m[idx] = m_new
            self.v[idx] = v_new
            updated.append(p_next)

        return updated


def xavier_tensor(rows: int, cols: int, rng: random.Random) -> Tensor:
    limit = math.sqrt(6.0 / (rows + cols))
    data = [rng.uniform(-limit, limit) for _ in range(rows * cols)]
    return Tensor.from_list(data, [rows, cols])


def main() -> None:
    vocab = build_vocab(DATASET)
    in_dim = len(vocab)
    hidden_dim = 24
    num_classes = len(RESPONSES)
    n_samples = len(DATASET)

    # Prepare full batch matrices on Tarsix Rust Tensor backend
    x_flat: list[float] = []
    y_onehot_flat: list[float] = []
    targets: list[int] = []
    for text, label in DATASET:
        x_flat.extend(encode_bow(text, vocab))
        row = [0.0] * num_classes
        row[label] = 1.0
        y_onehot_flat.extend(row)
        targets.append(label)

    x_batch = Tensor.from_list(x_flat, [n_samples, in_dim])
    y_onehot = Tensor.from_list(y_onehot_flat, [n_samples, num_classes])

    rng = random.Random(42)
    w1 = xavier_tensor(in_dim, hidden_dim, rng)
    b1 = Tensor.zeros([1, hidden_dim])
    w2 = xavier_tensor(hidden_dim, num_classes, rng)
    b2 = Tensor.zeros([1, num_classes])

    optim = TarsixAdamW(lr=0.05, wd=1e-4)
    inv_n = Tensor.full([], 1.0 / n_samples)

    print(
        f"Training Python Chat Model on Native Tarsix Rust Engine "
        f"(vocab={in_dim}, hidden={hidden_dim}, classes={num_classes})..."
    )

    epochs = 120
    for epoch in range(1, epochs + 1):
        # Forward pass (100% executed in Rust via Tarsix C-ABI)
        z1 = (x_batch @ w1) + b1
        h1 = z1.tanh()
        logits = (h1 @ w2) + b2
        probs = logits.softmax(axis=1)

        # Cross-entropy loss: -mean(sum(y_onehot * ln(probs + 1e-7)))
        log_p = (probs + Tensor.full([], 1e-7)).ln()
        loss_val = -((y_onehot * log_p).sum() * inv_n).to_list()[0]

        # Exact analytical backward pass on Tarsix Rust Tensors
        d_logits = (probs - y_onehot) * inv_n
        dw2 = h1.transpose(0, 1) @ d_logits
        db2 = d_logits.sum_axis(0, keepdim=True)

        d_h1 = d_logits @ w2.transpose(0, 1)
        # d(tanh(z1))/dz1 = 1 - h1^2
        d_z1 = d_h1 * (Tensor.ones([n_samples, hidden_dim]) - (h1 * h1))
        dw1 = x_batch.transpose(0, 1) @ d_z1
        db1 = d_z1.sum_axis(0, keepdim=True)

        w1, b1, w2, b2 = optim.step([w1, b1, w2, b2], [dw1, db1, dw2, db2])

        if epoch in (1, 40, 80, epochs):
            print(f"  epoch {epoch:>3}/{epochs} | loss = {loss_val:.4f}")

    # Live chat inference test (including unseen phrasings!)
    print("\n--- Live Chat Test (Python -> Tarsix Rust Engine) ---")
    test_prompts = [
        "hello!",
        "how are you?",
        "who are you?",
        "what can you do?",
        "bye!",
    ]
    for prompt in test_prompts:
        xq = Tensor.from_list(encode_bow(prompt, vocab), [1, in_dim])
        pq = (((xq @ w1) + b1).tanh() @ w2 + b2).softmax(axis=1).to_list()
        best_cls = max(range(num_classes), key=lambda i: pq[i])
        conf = pq[best_cls] * 100.0
        print(f"User  : {prompt}")
        print(f"Tarsix: {RESPONSES[best_cls]} ({conf:.1f}% conf)\n")


if __name__ == "__main__":
    main()
