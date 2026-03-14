# 🎸 Spectral Bridge '26 — Signal In-Painting via Stacked Cross-Attention Neural Process

> **Event:** Spectral Bridge | Cognizance, IIT Roorkee 2026  
> **Task:** Few-Shot Audio Signal In-Painting (Amortized Inference)  
> **Metric:** MSE on hidden Target points  

---

## 📌 Table of Contents

1. [Problem Summary](#1-problem-summary)
2. [Core Insight & Motivation](#2-core-insight--motivation)
3. [Architecture Overview](#3-architecture-overview)
4. [Feature Engineering](#4-feature-engineering)
5. [Data Pipeline & Augmentation](#5-data-pipeline--augmentation)
6. [Training Setup](#6-training-setup)
7. [Inference & Ensemble Strategy](#7-inference--ensemble-strategy)
8. [Hyperparameters](#8-hyperparameters)
9. [Repository Structure](#9-repository-structure)
10. [How to Run](#10-how-to-run)
11. [Results](#11-results)
12. [Key Design Decisions for Judges](#12-key-design-decisions-for-judges)

---

## 1. Problem Summary

Each of the 80,000 audio samples is a **100ms acoustic event** sampled at 1 kHz (100 time points). A subset of points are marked as **Context** (`Is_Context = 1`) — the surviving signal. The remaining **Target** points (`Is_Context = 0`) are missing and must be reconstructed.

The critical challenge: **every sample is a different instrument/signal type**. A model cannot learn a global average — it must infer the spectral signature *on the fly* from each sample's context points and extrapolate/interpolate the gaps. This is precisely the **Few-Shot In-Context Learning** regime.

---

## 2. Core Insight & Motivation

> *"The model must treat every sample as a fresh universe."* — Problem Statement

This framing maps directly to **Neural Processes (NPs)** — a family of meta-learning models designed to:

- Condition on a variable-length set of (x, y) context pairs
- Predict values at arbitrary query (target) locations
- Do so in a **single forward pass** (amortized inference ✅)

Standard NPs use a simple mean-aggregated encoder. We upgrade to a **Stacked Cross-Attention Neural Process** (inspired by Transformer NPs / Attentive NPs) for richer context encoding, giving the model the capacity to attend differently to each context point rather than averaging them.

---

## 3. Architecture Overview

```
Context Points (x_ctx, y_ctx)           Target Points (x_tgt)
        │                                       │
        ▼                                       ▼
 FourierTimeEmbedding                  FourierTimeEmbedding
 (K=32 sin/cos features)               (K=32 sin/cos features)
        │                                       │
        ▼                                       │
   ctx_token MLP                               ▼
   [time_emb ‖ y_value]              tgt_token MLP
        │                                       │
        ▼                    ┌──────────────────┘
     Key (K), Value (V)      │ Query (Q)
        │                    │
        ▼                    ▼
  ┌─────────────────────────────────┐
  │   CrossAttnBlock × N_LAYERS     │  ← stacked 4 times
  │   MultiheadAttention(Q, K, V)   │
  │   + LayerNorm + FFN + LayerNorm │
  └─────────────────────────────────┘
                │
                ▼
    [q_out ‖ tgt_time_emb ‖ x_tgt_raw]
                │
                ▼
          Decoder MLP (3 layers)
                │
                ▼
         Predicted Value (scalar)
```

### Components

| Module | Description |
|---|---|
| `FourierTimeEmbedding` | Encodes scalar time `t ∈ [0,1]` as `[t, sin(2πkt), cos(2πkt)]` for k=1…32, projected to d_model |
| `ctx_token MLP` | Fuses time embedding with the observed amplitude `y` into a Key/Value token |
| `tgt_token MLP` | Encodes target query positions into Query tokens |
| `CrossAttnBlock` | Standard Pre-LN cross-attention + FFN block; Query attends over all context Keys/Values |
| `Decoder MLP` | Takes attended query embedding + raw time features → scalar prediction |

---

## 4. Feature Engineering

### Fourier Time Embedding
Raw time values are in `[1ms, 100ms]`, normalized to `[0, 1]`. Rather than feeding a raw scalar, we expand it into a **Fourier feature vector**:

```
φ(t) = [t, sin(2π·1·t), cos(2π·1·t), sin(2π·2·t), cos(2π·2·t), ..., sin(2π·K·t), cos(2π·K·t)]
```
with **K = 32**, producing a 65-dimensional feature projected to `d_model = 128`.

**Why this matters:** Audio waveforms are fundamentally periodic. Fourier features give the model explicit access to harmonic structure without needing to learn it from scratch, making periodic signals far easier to reconstruct.

### Context Fusion
Each context token is formed by concatenating `[time_embedding(x), y_value]` and passing through a 2-layer MLP. This allows the model to jointly reason about *when* and *what amplitude* was observed.

---

## 5. Data Pipeline & Augmentation

### Dynamic Padding
Context and target set sizes vary across samples. We use **dynamic padding with attention masks** — sequences are padded to the longest in each batch, and `key_padding_mask` prevents the model from attending to padding tokens.

This avoids the information loss caused by truncating to a fixed `max_ctx` length.

### Training Augmentation: Random Context Split
During training, instead of using the fixed `Is_Context` flag, we **randomly re-split** each sample's 100 points:
- A random fraction `f ~ Uniform(0.5, 0.8)` of points becomes context
- The remaining points become targets

**Why:** This prevents the model from overfitting to the specific context/target distribution in training data, and teaches it to in-paint from *any* subset of observed points — making it robust at inference time.

---

## 6. Training Setup

| Component | Choice | Rationale |
|---|---|---|
| Loss | Masked MSE on target points only | Matches evaluation metric; padding tokens excluded |
| Optimizer | AdamW | Weight decay regularization prevents overfitting |
| LR Schedule | Cosine Annealing | Smooth decay avoids sharp loss spikes near convergence |
| Mixed Precision | `torch.cuda.amp` (FP16) | ~2× speedup on GPU with no accuracy cost |
| Gradient Clipping | max norm = 1.0 | Stabilizes training with large cross-attention blocks |
| Early Stopping | patience = 8 epochs | Halts when validation MSE stops improving |
| Validation Split | 10% of training data | Held-out evaluation with fixed `Is_Context` flags |

Training runs for up to **80 epochs** with a batch size of **128**, on a 90%/10% train/validation split.

---

## 7. Inference & Ensemble Strategy

### Ensemble of Seeds
We train **multiple models from different random seeds** and average their predictions at inference time:

```
Predicted_Value = mean(model_seed_1(x), model_seed_2(x), ...)
```

**Why ensembling works:** Each seed converges to a slightly different local minimum. Averaging reduces variance without increasing bias, consistently lowering MSE on held-out data.

### Streaming CSV Writer
Predictions are written to the submission CSV **incrementally** (batch-by-batch) to avoid memory overflow on large test sets — a practical engineering choice for the 8M+ row dataset.

---

## 8. Hyperparameters

```python
D_MODEL       = 128      
N_HEADS       = 8       
N_LAYERS      = 4        
DROPOUT       = 0.1      
FOURIER_K     = 32       
FF_MULT       = 4        

EPOCHS        = 80
BATCH_SIZE    = 128
LR            = 1e-3
WEIGHT_DECAY  = 1e-4
GRAD_CLIP     = 1.0
EARLY_STOP_PATIENCE = 8

AUG_CONTEXT_FRAC_RANGE = (0.5, 0.8)   
VAL_FRAC      = 0.10
INFER_BATCH_SIZE = 1024
```

---

## 9. Repository Structure

```
SpectralBridge_final.ipynb   ← Main notebook: data loading, model, training, inference
submission.csv               ← Final predictions (Sample_ID, Time_ms, Predicted_Value)
README.md                    ← This file
outputs_hybrid/
  └── best_seed999.pt        ← Best model checkpoint(s)
```

---

## 10. How to Run

### Prerequisites
```bash
pip install kaggle torch pandas numpy matplotlib tqdm
```

### Step-by-step

**1. Mount Google Drive & Download Data**
```python
from google.colab import drive
drive.mount('/content/drive')

```

**2. Set paths in Config cell**
```python
TRAIN_CSV = "/content/train_data/spectral_graffiti.csv"
TEST_CSV  = "/content/test_data/spectral_graffiti_test.csv"
OUT_DIR   = "/content/drive/MyDrive/outputs_hybrid"
```

**3. Run all cells sequentially**
The notebook is self-contained:
- Cells 1–7: Setup & data download
- Cell 8–9: Imports & config
- Cells 10–13: Data loading & visualization
- Cells 14–15: Dataset class & DataLoaders
- Cells 16–17: Model definition
- Cells 18–20: Training loop
- Cells 21–23: Inference & submission generation

**4. Output**
`submission.csv` is written to `OUT_DIR` with columns: `Sample_ID`, `Time_ms`, `Predicted_Value`

---

## 11. Results

| Split | MSE |
|---|---|
| Training (final epoch avg) | see notebook output |
| Validation (best checkpoint) | see notebook output |

*Exact values visible in the training curve plots within the notebook.*

---

## 12. Key Design Decisions for Judges

| # | Decision | Why It Matters |
|---|---|---|
| ✅ | **Amortized inference** (single forward pass) | Fully compliant with contest constraint — no per-sample optimization loops |
| ✅ | **Cross-attention over context** (not mean-pooling) | Allows selective, position-aware context reading — critical for non-stationary signals |
| ✅ | **Fourier time embeddings** | Injects frequency inductive bias matching the periodic nature of audio signals |
| ✅ | **Dynamic padding** (no fixed truncation) | Preserves all context information regardless of how many points survive tape degradation |
| ✅ | **Random context split augmentation** | Prevents overfitting to a specific context ratio; improves generalization to test distribution |
| ✅ | **Multi-seed ensemble** | Reduces prediction variance; consistent MSE improvement over single model |
| ✅ | **Streaming inference write** | Memory-safe handling of the full ~8M row test set |

---

## Dependencies

```
torch >= 2.0
pandas
numpy
matplotlib
tqdm
kaggle (for data download)
```

---

*Submission for Spectral Bridge, Cognizance 2026, IIT Roorkee.*
