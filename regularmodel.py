"""
Regular Float32 Language Model (Baseline)
-----------------------------------------
Standard float32 embeddings + linear layer (matrix multiplication) + softmax
trained with cross-entropy loss & gradient descent on the same dataset.
"""

import time
import numpy as np

dataset = [
    "vinayak is a programmer",
    "jyoti is a SDM",
    "anamika is a Doctor",
]
dataset = [s.lower() for s in dataset]

# Vocabulary
vocab = ["<PAD>"]
for sentence in dataset:
    for word in sentence.split():
        if word not in vocab:
            vocab.append(word)

token_to_id = {w: i for i, w in enumerate(vocab)}
id_to_token = {i: w for i, w in enumerate(vocab)}
pad_id = token_to_id["<PAD>"]

# Standard Float32 Embeddings & Linear Weights
rng = np.random.default_rng(42)
embed_dim = 16
context_len = 3
vocab_size = len(vocab)

embeddings = (rng.standard_normal((vocab_size, embed_dim)) * 0.1).astype(np.float32)
W = (rng.standard_normal((vocab_size, embed_dim * context_len)) * 0.1).astype(np.float32)
b = np.zeros(vocab_size, dtype=np.float32)


def encode_context(token_ids: list[int]) -> np.ndarray:
    padded = ([pad_id] * context_len + token_ids)[-context_len:]
    return np.concatenate([embeddings[tid] for tid in padded])


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


# Training pairs
samples = []
for sentence in dataset:
    tids = [token_to_id[w] for w in sentence.split()]
    for i in range(1, len(tids)):
        samples.append((tids[:i], tids[i]))

# Standard SGD Training (Float32 Matrix Multiplication + Cross-Entropy)
lr = 0.25
t0 = time.perf_counter()
epochs_run = 0
final_acc = 0.0

for epoch in range(1, 201):
    epochs_run = epoch
    correct = 0
    for ctx_ids, target_id in samples:
        x = encode_context(ctx_ids)          # float32 (48,)
        logits = W @ x + b                   # float32 matrix multiplication
        probs = softmax(logits)

        if int(np.argmax(probs)) == target_id:
            correct += 1

        # Cross-entropy gradient
        d_logits = probs.copy()
        d_logits[target_id] -= 1.0

        W -= lr * np.outer(d_logits, x)
        b -= lr * d_logits

        # Update embeddings
        d_x = W.T @ d_logits
        padded = ([pad_id] * context_len + ctx_ids)[-context_len:]
        for idx, tid in enumerate(padded):
            start = idx * embed_dim
            embeddings[tid] -= lr * d_x[start : start + embed_dim]

    final_acc = correct / len(samples)
    if correct == len(samples):
        break

train_ms = (time.perf_counter() - t0) * 1000.0
mem_kb = (W.nbytes + b.nbytes + embeddings.nbytes) / 1024.0

print(f"Regular Float32 Model | Accuracy: {final_acc * 100:.1f}% in {epochs_run} epoch(s)")
print(f"Weight dtype: {W.dtype} | Training time: {train_ms:.2f} ms | Memory: {mem_kb:.2f} KB")

# Interactive Test Loop
while True:
    try:
        prompt = input("\nPrompt likho (jaise 'vinayak is a', ya 'quit'): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")
        break
    if prompt in {"quit", "exit"}:
        print("Exiting.")
        break
    words = prompt.split()
    if not words or any(w not in token_to_id for w in words):
        print("Unknown word! Dataset ke words use karo.")
        continue

    tids = [token_to_id[w] for w in words]
    x = encode_context(tids)
    probs = softmax(W @ x + b)
    pred_id = int(np.argmax(probs))
    print(f"Prediction: {prompt} -> {id_to_token[pred_id]} (conf: {probs[pred_id]*100:.1f}%)")
