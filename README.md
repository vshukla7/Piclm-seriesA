# Picolm — Series A

A tiny **1.58-bit Ternary Language Model** built from scratch in **pure NumPy** (no PyTorch, TensorFlow, or heavy ML frameworks).

Combines:
- **Log-Scale Encoding** (`log10(id + 2)`) expanded into harmonic log-space vectors
- **Locality-Sensitive Hashing (LSH)** random hyperplanes → compact sparse `{0, 1}` binary buckets
- **1.58-bit Ternary Weights** strictly constrained to `{-1, 0, +1}` with addition-only updates (`np.clip(..., -1, 1)`) and **multiplication-free inference** (zero floating-point multiplications)
- **Single Checkpoint File** (`Series/picolm_a_model.npz`) shared across terminal chat, inspect mode, and the browser viewer
- **Class 1–5 Math Engine** (safe AST-based arithmetic/BODMAS, tables, fractions, percentages, LCM/HCF, prime/even/odd checks, geometry, unit conversions)
- **Interactive 3D Log-Space + Browser Chat** (`picolm_3d.html`) that runs the exact `.npz` weights directly in the browser and highlights matched tokens in gold

---

## Project Structure

```text
Picolm/
├── Series/
│   ├── Picolm-A.py          # Main talking 1.58-bit Ternary model (train / load / chat)
│   ├── utils.py             # Shared vocab, log-encoding, LSH, 3D viewer, math engine & save/load
│   └── picolm_a_model.npz   # Single saved model checkpoint
├── datasets/                # Downloaded Hugging Face conversational datasets
│   ├── alpaca.json
│   ├── dolly_500.json
│   ├── oasst_500.json
│   └── ultrachat.json
├── picolm_3d.html           # Offline interactive 3D Log-Space + Live Browser Chat
├── vinayakmodel.py          # Minimal tutorial 1.58-bit Ternary + Log + LSH script
├── regularmodel.py          # Standard float32 SGD baseline on the same dataset
└── report-1.md              # Side-by-side benchmark report (Ternary vs Float32)
```

---

## Latest `Picolm-A` Metrics

| Metric | Value |
| :--- | :--- |
| Intents / Phrasings | `49` replies (`190` prompt phrasings) |
| Vocabulary | `184` tokens |
| Weights | `49 × 2048 = 100,352` ternary params (`[-1, 0, 1]`) |
| Accuracy | `95.8%` (`200` epochs) |
| Training Time | `541.57 ms` |
| Memory Footprint | `272.00 KB` total (`98.00 KB` `int8` / **`19.42 KB`** @ 1.58-bit packed) |

See [report-1.md](report-1.md) for the comparison against the regular `float32` baseline (`vinayakmodel.py` vs `regularmodel.py`).

---

## Quick Start

### Requirements
- Python 3.10+
- `numpy`

```bash
pip install numpy
```

### Run `Picolm-A`
```bash
python Series/Picolm-A.py
```

1. Choose **`1 = Load saved model`** (loads `Series/picolm_a_model.npz` in milliseconds) or **`2 = Re-train & update`** (re-trains and updates the same `.npz` file).
2. **`picolm_3d.html`** automatically opens in your browser with the 3D Log-Space explorer and live 1.58-bit chatbox.
3. Choose **`0 = Inspect/Predict`** (shows LSH score & matched tokens) or **`1 = Terminal Chat`**.

### Example Prompts
- **Chat:** `hii`, `who are you`, `who is your creator`, `tell me a joke`, `secret message`
- **5th-Grade Math:** `125 + 375`, `(2 + 3) * 4`, `table of 7`, `1/2 + 1/4`, `25% of 200`, `lcm of 4 and 6`, `hcf of 12 and 18`, `is 17 prime`, `area of rectangle 8 and 5`, `5 km in meters`
- **Math Concepts:** `what is bodmas`, `angles in a triangle`, `roman numerals`

---

## Author

Created by **Vinayak** (`vshukla7`).
