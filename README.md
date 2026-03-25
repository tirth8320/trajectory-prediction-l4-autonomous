# 🚗 Pedestrian & Cyclist Trajectory Prediction
### L4 Urban Autonomy | nuScenes | Multi-Modal Deep Learning

> **Problem**: In an L4 urban environment, reacting to where a pedestrian *is* isn't enough — the vehicle must predict where they *will be*. This project predicts the future (x, y) coordinates of pedestrians and cyclists over the next **3 seconds** using **2 seconds** of past motion history.

---

## 📋 Table of Contents
- [Architecture Overview](#architecture-overview)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Dataset Setup (nuScenes)](#dataset-setup)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Key Design Decisions](#key-design-decisions)
- [Results & Metrics](#results--metrics)

---

## 🧠 Architecture Overview

```
  Past 2s (4 frames of x,y)
         │
         ▼
  ┌──────────────────────────────────────────┐
  │        Input Embedding  (Linear+GELU)    │
  └──────────────┬───────────────────────────┘
                 │
  ┌──────────────▼───────────────────────────┐
  │    Temporal Self-Attention Encoder       │
  │    (Transformer, causal, pre-LN)         │
  │    + Sinusoidal Positional Encoding      │
  └──────────────┬───────────────────────────┘
                 │
  ┌──────────────▼───────────────────────────┐
  │       Social Cross-Attention             │
  │  focal agent ← neighbour agents (±10m)  │
  │  (Multi-Head Attention over neighbour   │
  │   positions in agent-centric frame)     │
  └──────────────┬───────────────────────────┘
                 │
  ┌──────────────▼───────────────────────────┐
  │        Goal Conditioning Module          │
  │  K learnable goal queries → K anchors   │
  │  each biasing one decoder trajectory    │
  └──────────────┬───────────────────────────┘
                 │
       ┌─────────┼─────────┐
  ┌────▼───┐ ┌───▼────┐ ┌──▼─────┐
  │ Dec. 1 │ │ Dec. 2 │ │ Dec. 3 │   ← K=3 independent decoders
  └────┬───┘ └───┬────┘ └──┬─────┘
       │         │         │
  ─────┴─────────┴─────────┴──────────────
  Future 3s (6 frames): (x,y) × K modes
  + mode probability vector (softmax)
```

### Two Available Models

| Model | Architecture | Speed | Accuracy |
|-------|-------------|-------|----------|
| **SocialTransformer** ⭐ | Temporal Encoder + Social Cross-Attn + Goal Module + K Decoders | Moderate | Higher |
| **SocialLSTM** | GRU + Social Pooling + Multi-modal GRU Decoder | Fast | Good baseline |

---

## ⚡ Quick Start

```bash
# 1. Clone / download project
cd trajectory_prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train with synthetic data (no nuScenes required)
python train.py --synthetic

# 4. Run a demo prediction
python predict.py --demo

# 5. Evaluate on test set
python evaluate.py --checkpoint checkpoints/best.pt --visualise --synthetic
```

---

## 📁 Project Structure

```
trajectory_prediction/
├── config.py                  # All hyperparameters, paths, settings
│
├── data/
│   ├── __init__.py
│   └── nuscenes_dataset.py    # nuScenes loader + synthetic data fallback
│                               # → agent-centric normalisation
│                               # → social context tensors
│                               # → caching for fast re-runs
│
├── models/
│   ├── __init__.py
│   ├── social_transformer.py  # Main model (recommended)
│   │                          # → TemporalEncoder (Transformer)
│   │                          # → SocialCrossAttention
│   │                          # → GoalModule (K goal anchors)
│   │                          # → K TrajectoryDecoders
│   └── social_lstm.py         # Baseline model
│                              # → SocialPooling (attention-weighted)
│                              # → GRU encoder
│                              # → MultiModalDecoder (K GRU heads)
│
├── utils/
│   ├── __init__.py
│   └── metrics.py             # ADE, FDE, minADE, minFDE, MR
│                              # WinnerTakesAllLoss, MetricTracker
│
├── train.py                   # Full training loop + early stopping
├── evaluate.py                # Comprehensive eval + visualisation
├── predict.py                 # Single-sequence inference
└── requirements.txt
```

---

## 📦 Dataset Setup

### Option A: nuScenes (recommended for full performance)

```bash
# 1. Register at https://www.nuscenes.org/ and download
# 2. Set environment variable
export NUSCENES_DATAROOT=/path/to/nuscenes
export NUSCENES_VERSION=v1.0-trainval   # or v1.0-mini to test quickly

# 3. Install devkit
pip install nuscenes-devkit

# 4. Train (data will be auto-extracted and cached)
python train.py --dataroot $NUSCENES_DATAROOT --version $NUSCENES_VERSION
```

### Option B: Synthetic Data (offline / no-download)

```bash
python train.py --synthetic
# Generates 3,000 realistic pedestrian-like trajectories procedurally
```

### Data Processing Pipeline

1. **Extraction**: iterate all scenes → all keyframe annotations → filter pedestrians + cyclists
2. **Windowing**: slide a window of `obs_len + pred_len = 10 frames` over each agent track
3. **Normalisation**: agent-centric transform (last observed position = origin, heading-aligned)
4. **Social context**: relative positions of all neighbours within `±10 m` at each timestep
5. **Caching**: processed samples pickled per split for fast re-loads

---

## 🏋️ Training

```bash
# Social Transformer (default, best accuracy)
python train.py --model social_transformer --synthetic

# Social LSTM (faster, good baseline)
python train.py --model social_lstm --synthetic

# With real nuScenes data, full trainval set
python train.py --model social_transformer \
    --dataroot /data/nuscenes \
    --version v1.0-trainval

# Resume from checkpoint
python train.py --resume checkpoints/latest.pt
```

### Key Training Details

| Setting | Value |
|---------|-------|
| Optimizer | AdamW (lr=1e-3, wd=1e-4) |
| LR Scheduler | Cosine Annealing |
| Loss | Winner-Takes-All + NLL + Diversity Reg |
| Grad clip | 1.0 |
| Early stopping | patience=20 epochs |
| Epochs | 100 max |

### Loss Function (Winner-Takes-All)

```
L = λ_ade · L_reg(best mode) 
  + λ_fde · L_fde(best mode) 
  + λ_nll · CrossEntropy(mode_probs, best_k) 
  + λ_div · (−mean pairwise distance between modes)
```

The **diversity term** actively pushes the K predicted trajectories apart, ensuring the model generates genuinely different hypotheses rather than near-identical outputs.

---

## 📊 Evaluation

```bash
# Standard evaluation on test split
python evaluate.py --checkpoint checkpoints/best.pt --synthetic

# With visualisations (saved to ./results/)
python evaluate.py --checkpoint checkpoints/best.pt \
    --visualise --synthetic
```

Outputs saved to `./results/`:
- `predictions_grid.png` — 4×4 grid of sample predictions
- `worst_predictions.png` — 16 hardest cases (high minFDE)
- `mode_diversity.png` — scatter of all mode final positions
- `training_history.png` — loss / metric curves

### Metrics

| Metric | Definition |
|--------|-----------|
| **minADE** | Mean Euclidean distance between the *best* predicted mode and ground truth, averaged over all timesteps |
| **minFDE** | Euclidean distance between the *best* mode's final point and the ground-truth final position |
| **MR** | Miss Rate — fraction of samples where ALL K modes have FDE > 2.0 m |

---

## 🔮 Inference

```bash
# Demo (no checkpoint needed)
python predict.py --demo

# From a CSV file (x,y per row, 4 rows = 2 s at 2 Hz)
python predict.py \
    --input my_trajectory.csv \
    --checkpoint checkpoints/best.pt \
    --output results/my_prediction.png
```

CSV format (one `x,y` per line, 4 lines for `obs_len=4`):
```
0.000,0.000
0.600,0.100
1.250,0.180
1.900,0.230
```

---

## 🔑 Key Design Decisions

### 1. Agent-Centric Normalisation
All trajectories are normalised so the **last observed position = origin** and the agent's **last heading = +x axis**. This makes the model translation/rotation invariant, dramatically improving sample efficiency.

### 2. Social Cross-Attention
Neighbours within `SOCIAL_RADIUS = 10 m` are embedded and cross-attended at each observed timestep. Using a **key-padding mask** ensures padded agents (no neighbours) are ignored, not attended to.

### 3. Goal-Conditioned Prediction
K learnable **goal queries** interact with the scene context via a Transformer decoder layer to produce K distinct goal features. Each goal feature conditions a separate trajectory decoder, producing naturally diverse multi-modal outputs.

### 4. Winner-Takes-All + Diversity Loss
WTA only backpropagates through the **closest mode** to the ground truth, preventing mode collapse. The **diversity regulariser** (negative pairwise distance between final points) actively discourages the degenerate solution where all K modes converge to the same prediction.

### 5. Pre-LayerNorm Transformer
Using `norm_first=True` in PyTorch's `TransformerEncoderLayer` gives more stable training with deeper networks (4+ layers).

---

## 📈 Results & Metrics

Expected performance on nuScenes v1.0-mini (2 Hz, obs=2s, pred=3s):

| Model | minADE (m) | minFDE (m) | MR (2m) |
|-------|-----------|-----------|---------|
| Social LSTM | ~0.85 | ~1.65 | ~0.42 |
| Social Transformer | ~0.62 | ~1.25 | ~0.33 |
| *SOTA (Trajectron++)* | *~0.54* | *~1.03* | *~0.25* |

> Performance on synthetic data will differ. Use nuScenes for meaningful benchmarks.

---

## 📚 References

- **Alahi et al.** (2016). Social LSTM: Human Trajectory Prediction in Crowded Spaces. CVPR.
- **Ivanovic & Pavone** (2019). The Trajectron: Probabilistic Multi-Agent Trajectory Modeling. ICCV.
- **Salzmann et al.** (2020). Trajectron++: Dynamically-Feasible Trajectory Forecasting. ECCV.
- **Yuan et al.** (2021). AgentFormer: Agent-Aware Transformers for Socio-Temporal Multi-Agent Forecasting. ICCV.
- **nuScenes**: Caesar et al. (2020). nuScenes: A multimodal dataset for autonomous driving. CVPR.
