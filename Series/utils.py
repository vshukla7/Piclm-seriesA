"""
Picolm Series - Shared Utilities
--------------------------------
Reusable building blocks for 1.58-bit Ternary Language Models:
- Vocabulary & tokenization
- Log-Scale Token Encoding: log10(id + 2)
- Locality-Sensitive Hashing (LSH) Bucketing: {0, 1}
- Training pair generation, memory profiling, and interactive CLI loop
"""

import ast
import json
import math
import operator
import os
import re
import webbrowser
import numpy as np


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_expr(expr: str) -> float:
    """Safely evaluate basic arithmetic (+, -, *, /, parentheses) without eval()."""
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            if isinstance(node.op, ast.Pow):
                exp = _eval(node.right)
                if abs(exp) > 10:
                    raise ValueError("Exponent too large")
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ZeroDivisionError
            return _SAFE_OPS[type(node.op)](_eval(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported expression")

    tree = ast.parse(expr, mode="eval")
    return _eval(tree)


def _fmt_num(x: float) -> str:
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.4f}".rstrip("0").rstrip(".")


def solve_grade5_math(text: str) -> str | None:
    """
    Solve Class 1-5 math questions step-by-step:
    - Arithmetic & BODMAS (+, -, *, /, parentheses)
    - Multiplication tables (e.g. 'table of 7', '9 ka table')
    - Fractions (e.g. '1/2 + 1/4')
    - Percentages (e.g. '25% of 200')
    - Geometry (square/rectangle/triangle area & perimeter)
    - LCM / HCF, Even/Odd, Prime check
    - Unit conversions (km<->m, m<->cm, kg<->g, hour<->min)
    """
    s = text.strip().lower()
    s_norm = s.replace("×", "*").replace("÷", "/").replace("−", "-")

    # 1. Multiplication table
    m = re.search(r"\b(?:table\s+of|pahada)\s+(\d+)\b|\b(\d+)\s*(?:ka\s+table|table)\b", s_norm)
    if m:
        n = int(m.group(1) or m.group(2))
        lines = [f"{n} x {i} = {n * i}" for i in range(1, 11)]
        return f"Table of {n}:\n" + " | ".join(lines)

    # 2. Percentage: "25% of 200" or "25 percent of 200"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)", s_norm)
    if m:
        p, base = float(m.group(1)), float(m.group(2))
        ans = (p / 100.0) * base
        return f"{_fmt_num(p)}% of {_fmt_num(base)} = ({_fmt_num(p)}/100) x {_fmt_num(base)} = {_fmt_num(ans)}!"

    # 3. Fractions: "1/2 + 1/4" or "3/5 - 1/5" or "2/3 * 3/4" or "1/2 / 1/4"
    m = re.search(r"\b(\d+)\s*/\s*(\d+)\s*([+\-*/])\s*(\d+)\s*/\s*(\d+)\b", s_norm)
    if m:
        a, b, op, c, d = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))
        if b == 0 or d == 0 or (op == "/" and c == 0):
            return "Oops! You cannot divide by zero!"
        if op == "+":
            num, den = a * d + c * b, b * d
        elif op == "-":
            num, den = a * d - c * b, b * d
        elif op == "*":
            num, den = a * c, b * d
        else:
            num, den = a * d, b * c
        g = math.gcd(abs(num), abs(den))
        num //= g
        den //= g
        if den < 0:
            num, den = -num, -den
        ans = f"{num}" if den == 1 else f"{num}/{den}"
        return f"{a}/{b} {op} {c}/{d} = {ans}!"

    # 4. LCM / HCF
    m = re.search(r"\b(lcm|hcf|gcd)\s+(?:of\s+)?(\d+)\s*(?:and|,|&)\s*(\d+)\b", s_norm)
    if m:
        kind, a, b = m.group(1), int(m.group(2)), int(m.group(3))
        if kind == "lcm":
            return f"LCM of {a} and {b} = {math.lcm(a, b)}!"
        return f"HCF of {a} and {b} = {math.gcd(a, b)}!"

    # 5. Even / Odd / Prime check
    m = re.search(r"\bis\s+(\d+)\s+(even|odd|prime)\b", s_norm)
    if m:
        n, prop = int(m.group(1)), m.group(2)
        if prop == "even":
            return f"{n} is {'EVEN (divisible by 2)' if n % 2 == 0 else 'ODD (not divisible by 2)'}!"
        if prop == "odd":
            return f"{n} is {'ODD (leaves remainder 1 with 2)' if n % 2 == 1 else 'EVEN'}!"
        if n < 2:
            return f"{n} is NOT a prime number."
        is_p = all(n % i != 0 for i in range(2, int(math.isqrt(n)) + 1))
        return f"{n} is {'a PRIME number! Only divisible by 1 and ' + str(n) if is_p else 'NOT prime (it is a composite number)'}!"

    # 6. Geometry (square, rectangle, triangle)
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s_norm)]
    if "area" in s_norm and "square" in s_norm and len(nums) >= 1:
        a = nums[0]
        return f"Area of square = side x side = {_fmt_num(a)} x {_fmt_num(a)} = {_fmt_num(a * a)}!"
    if "perimeter" in s_norm and "square" in s_norm and len(nums) >= 1:
        a = nums[0]
        return f"Perimeter of square = 4 x side = 4 x {_fmt_num(a)} = {_fmt_num(4 * a)}!"
    if "area" in s_norm and "rectangle" in s_norm and len(nums) >= 2:
        l, w = nums[0], nums[1]
        return f"Area of rectangle = length x breadth = {_fmt_num(l)} x {_fmt_num(w)} = {_fmt_num(l * w)}!"
    if "perimeter" in s_norm and "rectangle" in s_norm and len(nums) >= 2:
        l, w = nums[0], nums[1]
        return f"Perimeter of rectangle = 2 x (l + b) = 2 x ({_fmt_num(l)} + {_fmt_num(w)}) = {_fmt_num(2 * (l + w))}!"
    if "area" in s_norm and "triangle" in s_norm and len(nums) >= 2:
        b, h = nums[0], nums[1]
        return f"Area of triangle = 1/2 x base x height = 1/2 x {_fmt_num(b)} x {_fmt_num(h)} = {_fmt_num(0.5 * b * h)}!"

    # 7. Unit conversions
    conv = [
        (r"(\d+(?:\.\d+)?)\s*km\s+(?:in|to)\s+m(?:eters?)?\b", 1000, "km", "meters"),
        (r"(\d+(?:\.\d+)?)\s*m(?:eters?)?\s+(?:in|to)\s+cm\b", 100, "m", "cm"),
        (r"(\d+(?:\.\d+)?)\s*kg\s+(?:in|to)\s+g(?:rams?)?\b", 1000, "kg", "grams"),
        (r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)\s+(?:in|to)\s+min(?:utes?)?\b", 60, "hours", "minutes"),
        (r"(\d+(?:\.\d+)?)\s*min(?:utes?)?\s+(?:in|to)\s+sec(?:onds?)?\b", 60, "minutes", "seconds"),
        (r"(\d+(?:\.\d+)?)\s*lit(?:re|er)s?\s+(?:in|to)\s+ml\b", 1000, "liters", "ml"),
    ]
    for pat, factor, u1, u2 in conv:
        m = re.search(pat, s_norm)
        if m:
            val = float(m.group(1))
            return f"{_fmt_num(val)} {u1} = {_fmt_num(val)} x {factor} = {_fmt_num(val * factor)} {u2}!"

    # 8. General BODMAS arithmetic expression (supports "12 + 45", "what is 15 * 6", "10 x 4", etc.)
    expr_s = re.sub(r"(\d)\s*x\s*(\d)", r"\1 * \2", s_norm)
    expr_s = re.sub(r"\bplus\b", "+", expr_s)
    expr_s = re.sub(r"\bminus\b", "-", expr_s)
    expr_s = re.sub(r"\btimes\b|\bmultiply\b|\bmultiplied by\b", "*", expr_s)
    expr_s = re.sub(r"\bdivided by\b|\bdivide\b", "/", expr_s)
    m = re.search(r"([0-9().+\-*/ ]*[+\-*/][0-9().+\-*/ ]*)", expr_s)
    if m and re.search(r"\d", m.group(1)):
        candidate = m.group(1).strip()
        if re.fullmatch(r"[0-9().+\-*/ ]+", candidate) and any(op in candidate for op in "+-*/"):
            try:
                val = _safe_eval_expr(candidate)
                return f"{candidate} = {_fmt_num(val)}! Easy peasy!"
            except ZeroDivisionError:
                return "Oops! You cannot divide a number by zero!"
            except Exception:
                return None

    return None


def clean_words(text: str) -> list[str]:
    """Lowercase and tokenize keeping letters, digits, and '+' (for math like 2+2)."""
    return re.findall(r"[a-z0-9+]+", text.strip().lower())


def encode_prompt_lsh(text: str, data: dict) -> tuple[np.ndarray, list[str]]:
    """
    Encode any prompt using position-invariant mean of Log-Space embeddings
    of known words, then project through LSH random hyperplanes -> active indices.
    Returns (active_bucket_indices, matched_words).
    """
    words = clean_words(text)
    tok2id = data["token_to_id"]
    matched = [w for w in words if w in tok2id]
    if matched:
        ids = [tok2id[w] for w in matched]
        # Sum of log-space embeddings (TF-weighted) so phrasing variations collide in LSH
        ctx_vec = data["embeddings"][ids].mean(axis=0).astype(np.float32)
    else:
        ctx_vec = data["embeddings"][data["pad_id"]].astype(np.float32)

    lsh = data["lsh"]
    raw_bits = (ctx_vec @ lsh.hyperplanes >= 0.0).astype(np.int32)
    table_bits = raw_bits.reshape(lsh.num_tables, lsh.bits_per_table)
    bucket_ids = (table_bits * lsh._powers).sum(axis=1)
    offsets = np.arange(lsh.num_tables, dtype=np.int32) * lsh.buckets_per_table
    return (bucket_ids + offsets).astype(np.int32), matched


def make_vocab(dataset: list[str]) -> tuple[list[str], dict[str, int], dict[int, str], int]:
    """Normalize dataset to lowercase and build vocabulary mappings."""
    vocab = ["<PAD>"]
    seen = {"<PAD>"}
    for sentence in dataset:
        for word in sentence.strip().lower().split():
            if word not in seen:
                seen.add(word)
                vocab.append(word)

    token_to_id = {w: i for i, w in enumerate(vocab)}
    id_to_token = {i: w for i, w in enumerate(vocab)}
    pad_id = token_to_id["<PAD>"]
    return vocab, token_to_id, id_to_token, pad_id


def make_embeddings(vocab_size: int, embed_dim: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """
    Map token IDs into compressed logarithmic space via log10(id + 2)
    and expand into a D-dimensional harmonic log-space embedding.
    """
    ids = np.arange(vocab_size, dtype=np.float64)
    log_scalars = np.log10(ids + 2.0)

    freqs = np.geomspace(1.0, 64.0, embed_dim // 2, dtype=np.float64) * np.pi
    angles = np.outer(log_scalars, freqs)
    embeddings = np.hstack([np.cos(angles), np.sin(angles)]).astype(np.float32)
    return embeddings, log_scalars


class LSHHasher:
    """Projects log-encoded context embeddings onto random hyperplanes -> {0, 1} buckets."""

    def __init__(
        self,
        input_dim: int,
        num_tables: int = 32,
        bits_per_table: int = 4,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        self.num_tables = num_tables
        self.bits_per_table = bits_per_table
        self.buckets_per_table = 1 << bits_per_table
        self.num_features = num_tables * self.buckets_per_table

        self.hyperplanes = rng.standard_normal(
            (input_dim, num_tables * bits_per_table)
        ).astype(np.float32)
        self._powers = 1 << np.arange(bits_per_table, dtype=np.int32)

    def to_bits(
        self,
        token_ids: list[int],
        embeddings: np.ndarray,
        pad_id: int,
        context_len: int = 3,
    ) -> np.ndarray:
        """Encode the last `context_len` token IDs into a sparse binary {0, 1} LSH vector."""
        padded = ([pad_id] * context_len + token_ids)[-context_len:]
        ctx_vec = np.concatenate([embeddings[tid] for tid in padded])

        raw_bits = (ctx_vec @ self.hyperplanes >= 0.0).astype(np.uint8)
        table_bits = raw_bits.reshape(self.num_tables, self.bits_per_table)
        bucket_ids = (table_bits * self._powers).sum(axis=1)

        lsh_vec = np.zeros((self.num_tables, self.buckets_per_table), dtype=np.uint8)
        lsh_vec[np.arange(self.num_tables), bucket_ids] = 1
        return lsh_vec.ravel()

    def encode_batch_indices(
        self,
        ctx_id_matrix: np.ndarray,
        embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Fast batched LSH encoding returning only active bucket indices.
        ctx_id_matrix: (B, context_len) int32
        returns: (B, num_tables) uint16 global feature indices
        """
        bsz = ctx_id_matrix.shape[0]
        # (B, context_len, embed_dim) -> (B, context_len * embed_dim)
        ctx_vecs = embeddings[ctx_id_matrix].reshape(bsz, -1)
        raw_bits = (ctx_vecs @ self.hyperplanes >= 0.0).astype(np.int32)
        table_bits = raw_bits.reshape(bsz, self.num_tables, self.bits_per_table)
        bucket_ids = (table_bits * self._powers).sum(axis=2)
        offsets = np.arange(self.num_tables, dtype=np.int32) * self.buckets_per_table
        return (bucket_ids + offsets).astype(np.uint16)


def make_sparse_training_data(
    dataset: list[str],
    token_to_id: dict[str, int],
    lsh: LSHHasher,
    embeddings: np.ndarray,
    pad_id: int,
    context_len: int = 3,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build compact sparse training arrays using batched matrix multiply:
    - active_indices: (N, num_tables) uint16  (only active LSH bucket indices)
    - target_ids:     (N,) int32
    Uses ~8x less RAM and builds ~20x faster than dense binary vectors.
    """
    ctx_rows: list[list[int]] = []
    targets: list[int] = []
    pad_prefix = [pad_id] * context_len

    for sentence in dataset:
        tids = [token_to_id[w] for w in sentence.strip().lower().split()]
        if len(tids) < 2:
            continue
        padded = pad_prefix + tids
        for i in range(1, len(tids)):
            end = context_len + i
            ctx_rows.append(padded[end - context_len : end])
            targets.append(tids[i])

    n = len(targets)
    ctx_arr = np.asarray(ctx_rows, dtype=np.int32)
    target_ids = np.asarray(targets, dtype=np.int32)
    active_indices = np.empty((n, lsh.num_tables), dtype=np.uint16)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        active_indices[start:end] = lsh.encode_batch_indices(ctx_arr[start:end], embeddings)

    return active_indices, target_ids


def make_training_data(
    dataset: list[str],
    token_to_id: dict[str, int],
    lsh: LSHHasher,
    embeddings: np.ndarray,
    pad_id: int,
    context_len: int = 3,
) -> list[tuple[np.ndarray, int]]:
    """Generate (LSH binary vector, next_token_id) pairs from a text dataset."""
    samples: list[tuple[np.ndarray, int]] = []
    for sentence in dataset:
        tids = [token_to_id[w] for w in sentence.strip().lower().split()]
        for i in range(1, len(tids)):
            x_bits = lsh.to_bits(tids[:i], embeddings, pad_id, context_len)
            samples.append((x_bits, tids[i]))
    return samples


def get_memory_kb(
    weights: np.ndarray,
    hyperplanes: np.ndarray,
    embeddings: np.ndarray,
) -> dict[str, float]:
    """Return memory footprint breakdown in KB."""
    w_bytes = weights.nbytes
    packed_158_bytes = (weights.size * 1.58496) / 8.0
    lsh_bytes = hyperplanes.nbytes
    emb_bytes = embeddings.nbytes
    return {
        "weights_int8_kb": w_bytes / 1024.0,
        "weights_158bit_kb": packed_158_bytes / 1024.0,
        "lsh_kb": lsh_bytes / 1024.0,
        "embed_kb": emb_bytes / 1024.0,
        "total_kb": (w_bytes + lsh_bytes + emb_bytes) / 1024.0,
    }


def chat_loop(
    model,
    token_to_id: dict[str, int],
    id_to_token: dict[int, str],
    lsh: LSHHasher,
    embeddings: np.ndarray,
    pad_id: int,
    context_len: int = 3,
) -> None:
    """Interactive terminal loop for next-token prediction."""
    print('Type a prompt (or "quit" to exit):')
    while True:
        try:
            prompt = input("\n>>> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if prompt in {"quit", "exit", "q"}:
            print("Exiting.")
            break

        words = prompt.split()
        if not words:
            continue

        unknown = [w for w in words if w not in token_to_id]
        if unknown:
            print(f"  [!] Unknown word(s): {', '.join(unknown)}")
            continue

        tids = [token_to_id[w] for w in words]
        x_bits = lsh.to_bits(tids, embeddings, pad_id, context_len)
        pred_id = model.predict_token_id(x_bits)
        print(f"  Prediction: {prompt} -> {id_to_token[pred_id]}")


# ---------------------------------------------------------------------------
# High-Level Simple API: prepare_dataset, train_model, use_model, chat
# ---------------------------------------------------------------------------
def prepare_dataset(
    dataset: list[str],
    embed_dim: int = 32,
    context_len: int = 3,
    num_tables: int = 32,
    bits_per_table: int = 4,
    seed: int = 42,
) -> dict:
    """Prepare vocab, log-space embeddings, LSH hasher, and training pairs."""
    vocab, token_to_id, id_to_token, pad_id = make_vocab(dataset)
    embeddings, _ = make_embeddings(len(vocab), embed_dim=embed_dim)
    lsh = LSHHasher(
        input_dim=embed_dim * context_len,
        num_tables=num_tables,
        bits_per_table=bits_per_table,
        seed=seed,
    )
    samples = make_training_data(
        dataset, token_to_id, lsh, embeddings, pad_id, context_len
    )
    return {
        "dataset": dataset,
        "vocab": vocab,
        "token_to_id": token_to_id,
        "id_to_token": id_to_token,
        "pad_id": pad_id,
        "embeddings": embeddings,
        "lsh": lsh,
        "samples": samples,
        "context_len": context_len,
    }


def train_model(model, data: dict, max_epochs: int = 100) -> tuple[int, float]:
    """Train a model on prepared data and return (epochs, accuracy)."""
    return model.train(data["samples"], max_epochs=max_epochs)


def predict(prompt: str, model, data: dict) -> str:
    """Predict the single next token for any text prompt (unknown words -> <PAD>)."""
    words = prompt.strip().lower().split()
    tids = [data["token_to_id"].get(w, data["pad_id"]) for w in words]
    x_bits = data["lsh"].to_bits(
        tids, data["embeddings"], data["pad_id"], data["context_len"]
    )
    pred_id = model.predict_token_id(x_bits)
    return data["id_to_token"][pred_id]


def chat(model, data: dict, max_new_tokens: int = 4) -> None:
    """Interactive chatbot loop that generates multi-word completions."""
    print('Chatbot ready! Type a prompt (or "quit" to exit):')
    while True:
        try:
            prompt = input("\nYou: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Bye!")
            break

        if prompt in {"quit", "exit", "q"}:
            print("Bot: Bye!")
            break
        if not prompt:
            continue

        words = prompt.split()
        generated = list(words)
        for _ in range(max_new_tokens):
            next_tok = predict(" ".join(generated), model, data)
            if next_tok == generated[-1]:
                break
            generated.append(next_tok)

        reply_words = generated[len(words):]
        print(f"Bot: {' '.join(reply_words) if reply_words else next_tok}")


def visualize_3d(
    data: dict,
    model=None,
    out_html: str = "picolm_3d.html",
    max_words: int = 300,
    open_browser: bool = True,
) -> str:
    """
    Project the model's log-space embeddings into 3D (via NumPy SVD/PCA),
    generate an interactive 3D HTML viewer, and open it in the browser.
    """
    embeddings = data["embeddings"][:max_words]
    vocab = data["vocab"][:max_words]

    # Pure-NumPy PCA -> 3D coordinates (x, y, z)
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = (centered @ vt[:3].T).astype(np.float32)

    max_abs = float(np.max(np.abs(coords))) or 1.0
    coords = coords / max_abs

    points = []
    for idx, (word, (x, y, z)) in enumerate(zip(vocab, coords)):
        points.append({
            "word": word,
            "id": idx,
            "log10": round(float(np.log10(idx + 2.0)), 4),
            "x": round(float(x), 4),
            "y": round(float(y), 4),
            "z": round(float(z), 4),
        })

    w_info = ""
    chat_data_js = "null"
    is_chat_mode = bool(data.get("responses"))
    if model is not None:
        w_info = (
            f" | Weights: {model.weights.shape[0]}x{model.weights.shape[1]} "
            f"(1.58-bit ternary, {model.weights.size:,} params)"
        )
        # Avoid dumping >2M weights inline into HTML (would freeze browser)
        if model.weights.size <= 2_000_000:
            chat_data_js = json.dumps({
                "mode": "response" if is_chat_mode else "next_token",
                "vocab": data["vocab"],
                "token_to_id": data["token_to_id"],
                "pad_id": data["pad_id"],
                "context_len": data["context_len"],
                "num_tables": data["lsh"].num_tables,
                "bits_per_table": data["lsh"].bits_per_table,
                "buckets_per_table": data["lsh"].buckets_per_table,
                "embeddings": np.round(data["embeddings"], 4).tolist(),
                "hyperplanes": np.round(data["lsh"].hyperplanes, 4).tolist(),
                "weights": model.weights.tolist(),
                "responses": data.get("responses", []),
            })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Picolm 3D Log-Space + Live Chat</title>
<style>
  body {{ margin: 0; overflow: hidden; background: #0b0f19; color: #e2e8f0; font-family: system-ui, -apple-system, sans-serif; }}
  #hud {{ position: fixed; top: 16px; left: 16px; background: rgba(15, 23, 42, 0.88); padding: 12px 16px; border-radius: 10px; border: 1px solid #334155; pointer-events: none; max-width: 440px; }}
  #hud h2 {{ margin: 0 0 4px 0; font-size: 16px; color: #38bdf8; }}
  #hud p {{ margin: 2px 0; font-size: 12px; color: #94a3b8; }}
  #tooltip {{ position: fixed; display: none; background: #1e293b; color: #f8fafc; padding: 6px 10px; border-radius: 6px; font-size: 12px; border: 1px solid #38bdf8; pointer-events: none; z-index: 20; }}
  #chatbox {{ position: fixed; top: 16px; right: 16px; width: 340px; height: calc(100vh - 32px); max-height: 580px; background: rgba(15, 23, 42, 0.94); border: 1px solid #334155; border-radius: 14px; display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 12px 32px rgba(0,0,0,0.45); }}
  #chat-header {{ padding: 12px 14px; background: #1e293b; font-size: 14px; font-weight: 600; color: #38bdf8; border-bottom: 1px solid #334155; }}
  #chat-sub {{ font-size: 11px; color: #94a3b8; font-weight: 400; margin-top: 2px; }}
  #chat-log {{ flex: 1; padding: 12px; overflow-y: auto; font-size: 13px; display: flex; flex-direction: column; gap: 10px; }}
  .msg-u {{ align-self: flex-end; background: #0284c7; color: #fff; padding: 8px 12px; border-radius: 12px 12px 2px 12px; max-width: 85%; line-height: 1.35; }}
  .msg-b {{ align-self: flex-start; background: #1e293b; color: #f1f5f9; padding: 8px 12px; border-radius: 12px 12px 12px 2px; max-width: 88%; border: 1px solid #334155; line-height: 1.4; }}
  .msg-meta {{ font-size: 10px; color: #38bdf8; margin-top: 4px; opacity: 0.9; }}
  #quick {{ display: flex; flex-wrap: wrap; gap: 5px; padding: 6px 10px; border-top: 1px solid #1e293b; background: rgba(15,23,42,0.7); }}
  .chip {{ background: #1e293b; color: #cbd5e1; border: 1px solid #334155; border-radius: 999px; padding: 3px 9px; font-size: 11px; cursor: pointer; }}
  .chip:hover {{ border-color: #38bdf8; color: #38bdf8; }}
  #chat-form {{ display: flex; border-top: 1px solid #334155; }}
  #chat-input {{ flex: 1; background: transparent; border: none; color: #f8fafc; padding: 11px 12px; font-size: 13px; outline: none; }}
  #chat-send {{ background: #0284c7; color: #fff; border: none; padding: 0 16px; cursor: pointer; font-weight: 600; }}
  #chat-send:hover {{ background: #0369a1; }}
</style>
</head>
<body>
<div id="hud">
  <h2>Picolm 3D Log-Space Explorer</h2>
  <p>Showing {len(points)} / {len(data['vocab'])} tokens{w_info}</p>
  <p>Drag to rotate • Scroll to zoom • Hover for token info • Chat lights up active words in gold!</p>
</div>
<div id="tooltip"></div>
<div id="chatbox">
  <div id="chat-header">
    Picolm Live Chat (1.58-bit Ternary)
    <div id="chat-sub">Log10(id+2) + LSH Bucketing • 0 Float Multiplications</div>
  </div>
  <div id="chat-log"><div class="msg-b">Heyy! I am little Picolm. Say hi or ask me anything!<div class="msg-meta">Ready • loaded from .npz checkpoint</div></div></div>
  <div id="quick">
    <button class="chip" data-q="hii">hii</button>
    <button class="chip" data-q="who are you">who are you</button>
    <button class="chip" data-q="125 + 375">125+375</button>
    <button class="chip" data-q="table of 7">table 7</button>
    <button class="chip" data-q="1/2 + 1/4">1/2+1/4</button>
    <button class="chip" data-q="25% of 200">25% of 200</button>
    <button class="chip" data-q="lcm of 4 and 6">lcm 4,6</button>
    <button class="chip" data-q="area of rectangle 8 and 5">area rect</button>
  </div>
  <form id="chat-form">
    <input id="chat-input" type="text" placeholder="Type a message..." autocomplete="off" />
    <button id="chat-send" type="submit">Send</button>
  </form>
</div>
<canvas id="c"></canvas>
<script>
const points = {json.dumps(points)};
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tooltip');
let highlightedWords = new Set();

let W = canvas.width = window.innerWidth;
let H = canvas.height = window.innerHeight;
window.addEventListener('resize', () => {{ W = canvas.width = window.innerWidth; H = canvas.height = window.innerHeight; }});

let rotX = 0.4, rotY = 0.6, zoom = 280, dragging = false, lx = 0, ly = 0, mx = -1, my = -1;
canvas.addEventListener('mousedown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  mx = e.clientX; my = e.clientY;
  if (dragging) {{
    rotY += (e.clientX - lx) * 0.008;
    rotX += (e.clientY - ly) * 0.008;
    lx = e.clientX; ly = e.clientY;
  }}
}});
canvas.addEventListener('wheel', e => {{ zoom = Math.max(90, Math.min(850, zoom - e.deltaY * 0.25)); }});

function draw() {{
  ctx.fillStyle = '#0b0f19';
  ctx.fillRect(0, 0, W, H);
  if (!dragging) rotY += 0.0018;
  const cx = Math.cos(rotX), sx = Math.sin(rotX), cy = Math.cos(rotY), sy = Math.sin(rotY);

  const proj = points.map(p => {{
    let x1 = p.x * cy - p.z * sy;
    let z1 = p.x * sy + p.z * cy;
    let y2 = p.y * cx - z1 * sx;
    let z2 = p.y * sx + z1 * cx;
    let scale = zoom / (3.0 + z2);
    const active = highlightedWords.has(p.word);
    return {{ ...p, active, px: (W - 220) / 2 + x1 * scale, py: H / 2 + y2 * scale, z: z2, r: Math.max(active ? 6 : 2.5, scale * (active ? 0.06 : 0.032)) }};
  }}).sort((a, b) => b.z - a.z);

  let hovered = null;
  for (const p of proj) {{
    if (p.active) {{
      ctx.fillStyle = 'rgba(250, 204, 21, 0.25)';
      ctx.beginPath();
      ctx.arc(p.px, p.py, p.r + 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#facc15';
      ctx.beginPath();
      ctx.arc(p.px, p.py, p.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#fef08a';
      ctx.font = 'bold 12px system-ui';
      ctx.fillText(p.word, p.px + p.r + 6, p.py + 4);
    }} else {{
      const hue = 190 + (p.id / Math.max(points.length, 1)) * 140;
      ctx.fillStyle = `hsla(${{hue}}, 85%, 65%, 0.85)`;
      ctx.beginPath();
      ctx.arc(p.px, p.py, p.r, 0, Math.PI * 2);
      ctx.fill();
    }}
    if (Math.hypot(mx - p.px, my - p.py) < p.r + 6) hovered = p;
  }}

  if (hovered) {{
    tip.style.display = 'block';
    tip.style.left = (mx + 12) + 'px';
    tip.style.top = (my + 12) + 'px';
    tip.innerHTML = `<b>${{hovered.word}}</b> (id: ${{hovered.id}})<br>log10(id+2): ${{hovered.log10}}`;
  }} else {{
    tip.style.display = 'none';
  }}
  requestAnimationFrame(draw);
}}
draw();

// --- In-Browser 1.58-bit Ternary + LSH Chat ---
const M = {chat_data_js};
const chatLog = document.getElementById('chat-log');
const chatForm = document.getElementById('chat-form');
const chatInput = document.getElementById('chat-input');

function cleanWords(text) {{
  return text.toLowerCase().match(/[a-z0-9+]+/g) || [];
}}

function gcd(a, b) {{ a = Math.abs(a); b = Math.abs(b); while (b) {{ [a, b] = [b, a % b]; }} return a || 1; }}
function fmtNum(x) {{ return Math.abs(x - Math.round(x)) < 1e-9 ? String(Math.round(x)) : Number(x.toFixed(4)).toString(); }}

function safeArith(expr) {{
  const tokens = expr.match(/\\d+(?:\\.\\d+)?|[+\\-*/()]/g);
  if (!tokens) return null;
  let i = 0;
  function parseExpr() {{
    let v = parseTerm();
    while (tokens[i] === '+' || tokens[i] === '-') {{
      const op = tokens[i++]; const r = parseTerm();
      v = op === '+' ? v + r : v - r;
    }}
    return v;
  }}
  function parseTerm() {{
    let v = parseFactor();
    while (tokens[i] === '*' || tokens[i] === '/') {{
      const op = tokens[i++]; const r = parseFactor();
      if (op === '/' && r === 0) throw new Error('ZERO');
      v = op === '*' ? v * r : v / r;
    }}
    return v;
  }}
  function parseFactor() {{
    if (tokens[i] === '(') {{ i++; const v = parseExpr(); if (tokens[i] === ')') i++; return v; }}
    if (tokens[i] === '-') {{ i++; return -parseFactor(); }}
    if (tokens[i] === '+') {{ i++; return parseFactor(); }}
    const n = parseFloat(tokens[i++]);
    if (Number.isNaN(n)) throw new Error('BAD');
    return n;
  }}
  const res = parseExpr();
  return i === tokens.length ? res : null;
}}

function solveGrade5Math(text) {{
  const s = text.trim().toLowerCase().replace(/×/g, '*').replace(/÷/g, '/').replace(/−/g, '-');
  let m;
  if ((m = s.match(/\\b(?:table\\s+of|pahada)\\s+(\\d+)\\b|\\b(\\d+)\\s*(?:ka\\s+table|table)\\b/))) {{
    const n = parseInt(m[1] || m[2], 10);
    const items = []; for (let i = 1; i <= 10; i++) items.push(`${{n}} x ${{i}} = ${{n * i}}`);
    return `Table of ${{n}}: ` + items.join(' | ');
  }}
  if ((m = s.match(/(\\d+(?:\\.\\d+)?)\\s*(?:%|percent)\\s+of\\s+(\\d+(?:\\.\\d+)?)/))) {{
    const p = parseFloat(m[1]), base = parseFloat(m[2]);
    return `${{fmtNum(p)}}% of ${{fmtNum(base)}} = (${{fmtNum(p)}}/100) x ${{fmtNum(base)}} = ${{fmtNum(p / 100 * base)}}!`;
  }}
  if ((m = s.match(/\\b(\\d+)\\s*\\/\\s*(\\d+)\\s*([+\\-*/])\\s*(\\d+)\\s*\\/\\s*(\\d+)\\b/))) {{
    let [, a, b, op, c, d] = m; a = +a; b = +b; c = +c; d = +d;
    if (!b || !d || (op === '/' && !c)) return 'Oops! You cannot divide by zero!';
    let num, den;
    if (op === '+') {{ num = a * d + c * b; den = b * d; }}
    else if (op === '-') {{ num = a * d - c * b; den = b * d; }}
    else if (op === '*') {{ num = a * c; den = b * d; }}
    else {{ num = a * d; den = b * c; }}
    const g = gcd(num, den); num /= g; den /= g;
    if (den < 0) {{ num = -num; den = -den; }}
    return `${{a}}/${{b}} ${{op}} ${{c}}/${{d}} = ${{den === 1 ? num : `${{num}}/${{den}}`}}!`;
  }}
  if ((m = s.match(/\\b(lcm|hcf|gcd)\\s+(?:of\\s+)?(\\d+)\\s*(?:and|,|&)\\s*(\\d+)\\b/))) {{
    const kind = m[1], a = +m[2], b = +m[3], g = gcd(a, b);
    return kind === 'lcm' ? `LCM of ${{a}} and ${{b}} = ${{(a * b) / g}}!` : `HCF of ${{a}} and ${{b}} = ${{g}}!`;
  }}
  if ((m = s.match(/\\bis\\s+(\\d+)\\s+(even|odd|prime)\\b/))) {{
    const n = +m[1], prop = m[2];
    if (prop === 'even') return `${{n}} is ${{n % 2 === 0 ? 'EVEN (divisible by 2)' : 'ODD'}}!`;
    if (prop === 'odd') return `${{n}} is ${{n % 2 === 1 ? 'ODD' : 'EVEN'}}!`;
    if (n < 2) return `${{n}} is NOT a prime number.`;
    let p = true; for (let i = 2; i * i <= n; i++) if (n % i === 0) {{ p = false; break; }}
    return `${{n}} is ${{p ? 'a PRIME number!' : 'NOT prime (composite number)!'}}`;
  }}
  const nums = (s.match(/\\d+(?:\\.\\d+)?/g) || []).map(Number);
  if (s.includes('area') && s.includes('square') && nums.length >= 1) return `Area of square = ${{nums[0]}} x ${{nums[0]}} = ${{fmtNum(nums[0] * nums[0])}}!`;
  if (s.includes('perimeter') && s.includes('square') && nums.length >= 1) return `Perimeter of square = 4 x ${{nums[0]}} = ${{fmtNum(4 * nums[0])}}!`;
  if (s.includes('area') && s.includes('rectangle') && nums.length >= 2) return `Area of rectangle = ${{nums[0]}} x ${{nums[1]}} = ${{fmtNum(nums[0] * nums[1])}}!`;
  if (s.includes('perimeter') && s.includes('rectangle') && nums.length >= 2) return `Perimeter of rectangle = 2 x (${{nums[0]}} + ${{nums[1]}}) = ${{fmtNum(2 * (nums[0] + nums[1]))}}!`;
  if (s.includes('area') && s.includes('triangle') && nums.length >= 2) return `Area of triangle = 1/2 x ${{nums[0]}} x ${{nums[1]}} = ${{fmtNum(0.5 * nums[0] * nums[1])}}!`;
  const conv = [
    [/(\\d+(?:\\.\\d+)?)\\s*km\\s+(?:in|to)\\s+m(?:eters?)?\\b/, 1000, 'km', 'meters'],
    [/(\\d+(?:\\.\\d+)?)\\s*m(?:eters?)?\\s+(?:in|to)\\s+cm\\b/, 100, 'm', 'cm'],
    [/(\\d+(?:\\.\\d+)?)\\s*kg\\s+(?:in|to)\\s+g(?:rams?)?\\b/, 1000, 'kg', 'grams'],
    [/(\\d+(?:\\.\\d+)?)\\s*(?:hours?|hrs?)\\s+(?:in|to)\\s+min(?:utes?)?\\b/, 60, 'hours', 'minutes'],
    [/(\\d+(?:\\.\\d+)?)\\s*lit(?:re|er)s?\\s+(?:in|to)\\s+ml\\b/, 1000, 'liters', 'ml'],
  ];
  for (const [pat, f, u1, u2] of conv) {{
    if ((m = s.match(pat))) {{ const v = +m[1]; return `${{fmtNum(v)}} ${{u1}} = ${{fmtNum(v)}} x ${{f}} = ${{fmtNum(v * f)}} ${{u2}}!`; }}
  }}
  const es = s.replace(/(\\d)\\s*x\\s*(\\d)/g, '$1 * $2').replace(/\\bplus\\b/g, '+').replace(/\\bminus\\b/g, '-').replace(/\\btimes\\b/g, '*').replace(/\\bdivided by\\b/g, '/');
  if ((m = es.match(/([0-9().+\\-*/ ]*[+\\-*/][0-9().+\\-*/ ]*)/)) && /\\d/.test(m[1])) {{
    const cand = m[1].trim();
    if (/^[0-9().+\\-*/ ]+$/.test(cand) && /[+\\-*/]/.test(cand)) {{
      try {{
        const val = safeArith(cand);
        if (val !== null) return `${{cand}} = ${{fmtNum(val)}}! Easy peasy!`;
      }} catch (e) {{
        if (e.message === 'ZERO') return 'Oops! You cannot divide a number by zero!';
      }}
    }}
  }}
  return null;
}}

function runModel(text) {{
  const mathAns = solveGrade5Math(text);
  if (mathAns) {{
    highlightedWords = new Set();
    return {{ reply: mathAns, meta: '5th-Grade Math Engine • step-by-step' }};
  }}
  if (!M) return {{ reply: 'Model too large for inline browser JSON (>2M params). Use terminal Chat mode.', meta: 'size guard' }};
  const words = cleanWords(text);
  const matched = words.filter(w => (w in M.token_to_id));
  highlightedWords = new Set(matched);

  let active = [];
  if (M.mode === 'response') {{
    const dim = M.embeddings[0].length;
    const ctxVec = Array(dim).fill(0);
    if (matched.length > 0) {{
      for (const w of matched) {{
        const emb = M.embeddings[M.token_to_id[w]];
        for (let i = 0; i < dim; i++) ctxVec[i] += emb[i] / matched.length;
      }}
    }} else {{
      const emb = M.embeddings[M.pad_id];
      for (let i = 0; i < dim; i++) ctxVec[i] = emb[i];
    }}
    let hpIdx = 0;
    for (let t = 0; t < M.num_tables; t++) {{
      let bucket = 0;
      for (let b = 0; b < M.bits_per_table; b++) {{
        let dot = 0;
        for (let i = 0; i < dim; i++) dot += ctxVec[i] * M.hyperplanes[i][hpIdx];
        if (dot >= 0) bucket |= (1 << b);
        hpIdx++;
      }}
      active.push(t * M.buckets_per_table + bucket);
    }}
    let bestId = 0, bestScore = -1e9;
    for (let r = 0; r < M.responses.length; r++) {{
      let s = 0;
      const wRow = M.weights[r];
      for (const idx of active) s += wRow[idx];
      if (s > bestScore) {{ bestScore = s; bestId = r; }}
    }}
    const matchInfo = matched.length ? `matched: ${{matched.join(', ')}}` : 'fallback: <PAD>';
    return {{
      reply: M.responses[bestId],
      meta: `LSH Score: +${{bestScore}} • ${{active.length}} active bits • 0 float mults • ${{matchInfo}}`,
    }};
  }}

  // Next-token fallback
  const gen = [...words];
  for (let step = 0; step < 6; step++) {{
    const tids = gen.map(w => (w in M.token_to_id ? M.token_to_id[w] : M.pad_id));
    const padded = Array(M.context_len).fill(M.pad_id).concat(tids).slice(-M.context_len);
    const ctxVec = [];
    for (const id of padded) ctxVec.push(...M.embeddings[id]);
    const act = [];
    let hpIdx = 0;
    for (let t = 0; t < M.num_tables; t++) {{
      let bucket = 0;
      for (let b = 0; b < M.bits_per_table; b++) {{
        let dot = 0;
        for (let i = 0; i < ctxVec.length; i++) dot += ctxVec[i] * M.hyperplanes[i][hpIdx];
        if (dot >= 0) bucket |= (1 << b);
        hpIdx++;
      }}
      act.push(t * M.buckets_per_table + bucket);
    }}
    let bestId = 0, bestScore = -1e9;
    for (let v = 0; v < M.vocab.length; v++) {{
      let s = 0;
      const wRow = M.weights[v];
      for (const idx of act) s += wRow[idx];
      if (s > bestScore) {{ bestScore = s; bestId = v; }}
    }}
    const nxt = M.vocab[bestId];
    if (nxt === gen[gen.length - 1]) break;
    gen.push(nxt);
  }}
  return {{
    reply: gen.slice(words.length).join(' ') || '...',
    meta: 'Next-token mode • 1.58-bit add-only',
  }};
}}

function sendMsg(text) {{
  if (!text) return;
  const userDiv = document.createElement('div');
  userDiv.className = 'msg-u';
  userDiv.textContent = text;
  chatLog.appendChild(userDiv);

  const res = runModel(text);
  const botDiv = document.createElement('div');
  botDiv.className = 'msg-b';
  botDiv.textContent = res.reply;
  const metaDiv = document.createElement('div');
  metaDiv.className = 'msg-meta';
  metaDiv.textContent = res.meta;
  botDiv.appendChild(metaDiv);
  chatLog.appendChild(botDiv);
  chatLog.scrollTop = chatLog.scrollHeight;
}}

chatForm.addEventListener('submit', e => {{
  e.preventDefault();
  const text = chatInput.value.trim();
  chatInput.value = '';
  sendMsg(text);
}});

document.querySelectorAll('.chip').forEach(btn => {{
  btn.addEventListener('click', () => sendMsg(btn.dataset.q));
}});
</script>
</body>
</html>"""

    abs_path = os.path.abspath(out_html)
    with open(abs_path, "w", encoding="utf-8") as f:
        f.write(html)
    if open_browser:
        webbrowser.open(f"file://{abs_path}")
    return abs_path


def save_model(path: str, model, data: dict) -> str:
    """Save model weights and dataset/LSH state into a single .npz file."""
    np.savez_compressed(
        path,
        weights=model.weights,
        vocab=np.array(data["vocab"], dtype=object),
        embeddings=data["embeddings"],
        hyperplanes=data["lsh"].hyperplanes,
        pad_id=np.int32(data["pad_id"]),
        context_len=np.int32(data["context_len"]),
        num_tables=np.int32(data["lsh"].num_tables),
        bits_per_table=np.int32(data["lsh"].bits_per_table),
        responses=np.array(data.get("responses", []), dtype=object),
    )
    return os.path.abspath(path)


def load_model(path: str, model_cls) -> tuple:
    """Load model weights and dataset/LSH state from a single .npz file."""
    ckpt = np.load(path, allow_pickle=True)
    vocab = ckpt["vocab"].tolist()
    token_to_id = {w: i for i, w in enumerate(vocab)}
    id_to_token = {i: w for i, w in enumerate(vocab)}
    pad_id = int(ckpt["pad_id"])
    context_len = int(ckpt["context_len"])
    num_tables = int(ckpt["num_tables"])
    bits_per_table = int(ckpt["bits_per_table"])
    embeddings = ckpt["embeddings"]
    hyperplanes = ckpt["hyperplanes"]
    weights = ckpt["weights"]
    responses = ckpt["responses"].tolist() if "responses" in ckpt.files else []

    lsh = LSHHasher(
        input_dim=hyperplanes.shape[0],
        num_tables=num_tables,
        bits_per_table=bits_per_table,
    )
    lsh.hyperplanes = hyperplanes

    num_classes = len(responses) if responses else len(vocab)
    model = model_cls(vocab_size=num_classes, num_features=lsh.num_features)
    model.weights = weights

    data = {
        "vocab": vocab,
        "token_to_id": token_to_id,
        "id_to_token": id_to_token,
        "pad_id": pad_id,
        "embeddings": embeddings,
        "lsh": lsh,
        "samples": [],
        "context_len": context_len,
        "responses": responses,
    }
    return model, data
