# Report 1: 1.58-bit Ternary LM vs. Regular Float32 LM

Comparison of two NumPy-based language models trained on the exact same 3-sentence dataset (`"vinayak is a programmer"`, `"jyoti is a sdm"`, `"anamika is a doctor"` — 9 vocabulary tokens, 9 next-token training pairs):

- **Picolm (`vinayakmodel.py`)**: Log-Space Encoding (`log10(id + 2)`) + LSH Bucketing (`{0, 1}`) + 1.58-bit Ternary Weights (`{-1, 0, +1}`)
- **Regular (`regularmodel.py`)**: Standard `float32` Embeddings + Linear Layer (`W @ x + b`) + Softmax + Cross-Entropy SGD

---

## 1. Side-by-Side Benchmark

| Metric | `vinayakmodel.py` (1.58-bit + Log + LSH) | `regularmodel.py` (Regular Float32) |
| :--- | :--- | :--- |
| **Weight Representation** | `int8` strictly in `{-1, 0, +1}` (1.58-bit) | `float32` continuous weights |
| **Token Encoding** | `log10(id + 2)` → 16-D harmonic vector | Learned `float32` 16-D embeddings |
| **Context Mixing** | LSH random hyperplanes → 256 sparse `{0, 1}` bits | Concatenated `float32` vector (48-D) |
| **Inference Math** | **Addition-only** (`W[:, mask].sum()`, 0 multiplications) | **Float32 Matrix Multiplication** (`W @ x + b`) + `exp`/`softmax` |
| **Training Rule** | Addition-only `np.clip(..., -1, 1)` | SGD + Cross-Entropy backprop (`np.outer`, `W.T @ d_logits`) |
| **Epochs to 100% Acc** | **3 epochs** | **7 epochs** |
| **Training Time** | **0.36 ms** (~3.8× faster) | **1.38 ms** |
| **Total Memory** | **14.81 KB** (includes 256-bit LSH projection table) | **2.29 KB** |
| **Predictions** | `vinayak is a → programmer`<br>`jyoti is a → sdm`<br>`anamika is a → doctor` | `vinayak is a → programmer` (68.0%)<br>`jyoti is a → sdm` (58.4%)<br>`anamika is a → doctor` (85.4%) |

---

## 2. Key Takeaways

1. **Speed & Hardware Efficiency (`vinayakmodel.py`):**
   - Trained in **0.36 ms** (3 epochs) vs **1.38 ms** (7 epochs) for the regular model.
   - Inference uses **zero floating-point multiplications** — only integer additions over 16 active LSH bits, making it ideal for CPUs and low-power edge devices.
2. **Memory Trade-off on Tiny Vocabularies:**
   - On a tiny 9-word dataset, `regularmodel.py` uses less total RAM (**2.29 KB**) because it doesn't store LSH random hyperplanes.
   - At larger scales (thousands/millions of parameters), 1.58-bit ternary weights (`log2(3) ≈ 1.58` bits/weight vs `32` bits/weight) use **~20× less weight memory** than `float32`.
3. **Probability Calibration (`regularmodel.py`):**
   - `regularmodel.py` outputs calibrated confidence percentages via `softmax` (e.g., `68.0%`, `58.4%`, `85.4%`), whereas `vinayakmodel.py` outputs raw integer scores for fast argmax selection.
