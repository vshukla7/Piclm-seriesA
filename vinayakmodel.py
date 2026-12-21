import numpy as np
import time
dataset =[
    "vinayak is a programmer",
    "jyoti is a SDM",
    "anamika is a Doctor"
]

dataset = [tokens.lower() for tokens in dataset]
#now we have a lowecase dataset ready to use 

#converting word to numbers tokenizer
vocab = ["<PAD>"]
for sentence in dataset:
    for word in sentence.split():
        if word not in vocab:
            vocab.append(word)

token_to_id = {w: i for i, w in enumerate(vocab)}
id_to_token = {i: w for i, w in enumerate(vocab)}
pad_id = token_to_id["<PAD>"]

print("Vocabulary:", token_to_id)

#creating log and vector space 

# Step 3: Log-Scale Encoding (har word ID -> 16-D log-space fingerprint)
embed_dim = 16
ids = np.arange(len(vocab), dtype=np.float64)       # [0, 1, 2, ..., 8]
log_scalars = np.log10(ids + 2.0)                   # log10(id + 2) compression

# Single log number ko 16-D vector me expand karna (8 cos + 8 sin)
freqs = np.geomspace(1.0, 32.0, embed_dim // 2) * np.pi
angles = np.outer(log_scalars, freqs)               # shape: (9, 8)
embeddings = np.hstack([np.cos(angles), np.sin(angles)]).astype(np.float32)

print("Embeddings shape:", embeddings.shape)       
print("vinayak log10:", round(float(log_scalars[token_to_id["vinayak"]]), 4))
print("vinayak vector (first 4):", embeddings[token_to_id["vinayak"]][:4])

# Step 4: LSH Bucketing (Context Embeddings -> 0/1 Binary Buckets)
context_len = 3
num_tables = 16
bits_per_table = 4
buckets_per_table = 1 << bits_per_table          # 2^4 = 16 buckets per table
num_features = num_tables * buckets_per_table     # 16 * 16 = 256 binary features

rng = np.random.default_rng(42)
hyperplanes = rng.standard_normal(
    (embed_dim * context_len, num_tables * bits_per_table)
).astype(np.float32)
powers = 1 << np.arange(bits_per_table, dtype=np.int32)  # [1, 2, 4, 8]

def encode_context_to_lsh(token_ids: list[int]) -> np.ndarray:
    padded = ([pad_id] * context_len + token_ids)[-context_len:]
    ctx_vec = np.concatenate([embeddings[tid] for tid in padded])
    raw_bits = (ctx_vec @ hyperplanes >= 0.0).astype(np.uint8)
    table_bits = raw_bits.reshape(num_tables, bits_per_table)
    bucket_ids = (table_bits * powers).sum(axis=1)
    lsh_vec = np.zeros((num_tables, buckets_per_table), dtype=np.uint8)
    lsh_vec[np.arange(num_tables), bucket_ids] = 1
    return lsh_vec.ravel()

# Step 5: Training Pairs + 1.58-bit Ternary Weights {-1, 0, +1}
samples = []
for sentence in dataset:
    tids = [token_to_id[w] for w in sentence.split()]
    for i in range(1, len(tids)):
        x_bits = encode_context_to_lsh(tids[:i])
        samples.append((x_bits, tids[i]))

# Weights strictly in {-1, 0, +1} (1.58-bit ternary)
W = rng.choice(
    np.array([-1, 0, 1], dtype=np.int8),
    size=(len(vocab), num_features),
)

t0 = time.perf_counter()
for epoch in range(1, 51):
    correct = 0
    for x_bits, target_id in samples:
        mask = x_bits.astype(bool)
        # Multiplication-free forward pass (sirf integer addition!)
        scores = W[:, mask].sum(axis=1, dtype=np.int32)
        pred_id = int(np.argmax(scores))

        if pred_id == target_id:
            correct += 1
        else:
            # Addition-only update clipped to {-1, 0, +1}
            W[target_id, mask] = np.clip(W[target_id, mask] + 1, -1, 1)
            W[pred_id, mask] = np.clip(W[pred_id, mask] - 1, -1, 1)

    if correct == len(samples):
        print(f"100% Accuracy achieved in {epoch} epoch(s)!")
        break

train_ms = (time.perf_counter() - t0) * 1000.0
mem_kb = (W.nbytes + hyperplanes.nbytes + embeddings.nbytes) / 1024.0
print("Unique weights:", np.unique(W).tolist())
print(f"Training time: {train_ms:.2f} ms | Memory: {mem_kb:.2f} KB")

# Step 6: Interactive Test Loop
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
    mask = encode_context_to_lsh(tids).astype(bool)
    pred_id = int(np.argmax(W[:, mask].sum(axis=1, dtype=np.int32)))
    print(f"Prediction: {prompt} -> {id_to_token[pred_id]}")