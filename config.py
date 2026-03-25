"""
config.py — Central configuration for trajectory prediction project.
All hyperparameters, paths, and model settings live here.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional


# ─────────────────────────────────────────────
#  Paths
# ─────────────────────────────────────────────
NUSCENES_DATAROOT = os.environ.get("NUSCENES_DATAROOT", "./data/nuscenes")
NUSCENES_VERSION  = os.environ.get("NUSCENES_VERSION",  "v1.0-mini")  # change to "v1.0-trainval" for full set
CHECKPOINT_DIR    = "./checkpoints"
LOG_DIR           = "./logs"
RESULTS_DIR       = "./results"


# ─────────────────────────────────────────────
#  Temporal Settings (core to the problem)
# ─────────────────────────────────────────────
SAMPLE_RATE_HZ  = 2          # nuScenes annotates at 2 Hz
OBS_SECONDS     = 2          # 2 s of past motion  → 4 frames
PRED_SECONDS    = 3          # 3 s future          → 6 frames
OBS_LEN         = OBS_SECONDS  * SAMPLE_RATE_HZ   # 4
PRED_LEN        = PRED_SECONDS * SAMPLE_RATE_HZ   # 6


# ─────────────────────────────────────────────
#  Social Context
# ─────────────────────────────────────────────
MAX_AGENTS      = 32         # max neighbours considered per scene
SOCIAL_RADIUS   = 10.0       # metres — neighbourhood radius


# ─────────────────────────────────────────────
#  Multi-modal Prediction
# ─────────────────────────────────────────────
NUM_MODES       = 3          # K most-likely trajectories


# ─────────────────────────────────────────────
#  Model Hyperparameters
# ─────────────────────────────────────────────
@dataclass
class ModelConfig:
    model_type: str          = "social_transformer"  # "social_lstm" | "social_transformer"
    input_dim: int           = 2      # (x, y) — extendable to (x, y, vx, vy, ax, ay)
    hidden_dim: int          = 256
    num_heads: int           = 8      # Transformer MHA heads
    num_layers: int          = 4      # Transformer encoder layers
    dropout: float           = 0.1
    obs_len: int             = OBS_LEN
    pred_len: int            = PRED_LEN
    num_modes: int           = NUM_MODES
    max_agents: int          = MAX_AGENTS
    social_radius: float     = SOCIAL_RADIUS
    goal_conditioned: bool   = True   # Goal-conditioned prediction


# ─────────────────────────────────────────────
#  Training Hyperparameters
# ─────────────────────────────────────────────
@dataclass
class TrainConfig:
    batch_size: int          = 32
    num_epochs: int          = 100
    learning_rate: float     = 1e-3
    weight_decay: float      = 1e-4
    lr_scheduler: str        = "cosine"   # "step" | "cosine" | "plateau"
    lr_step_size: int        = 30
    lr_gamma: float          = 0.5
    gradient_clip: float     = 1.0
    early_stopping_patience: int = 20
    val_freq: int            = 1          # validate every N epochs
    save_best: bool          = True
    seed: int                = 42
    num_workers: int         = 4
    device: str              = "auto"     # "auto" | "cpu" | "cuda" | "mps"

    # Loss weights
    ade_weight: float        = 1.0
    fde_weight: float        = 1.0
    nll_weight: float        = 0.5       # negative log-likelihood for mode probs
    diversity_weight: float  = 0.1       # encourage diverse modes


# ─────────────────────────────────────────────
#  Evaluation Settings
# ─────────────────────────────────────────────
@dataclass
class EvalConfig:
    metrics: List[str]       = field(default_factory=lambda: ["minADE", "minFDE", "MR"])
    miss_threshold: float    = 2.0       # metres — for Miss Rate metric
    num_modes: int           = NUM_MODES


# Instantiated defaults (import these directly)
MODEL_CFG = ModelConfig()
TRAIN_CFG = TrainConfig()
EVAL_CFG  = EvalConfig()
