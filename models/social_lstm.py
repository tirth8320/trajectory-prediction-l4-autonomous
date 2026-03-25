"""
models/social_lstm.py
─────────────────────────────────────────────────────────────────────────────
Social-LSTM baseline model for pedestrian trajectory prediction.

Architecture (Alahi et al. 2016, extended):
  ┌─────────────────────────────────────────────┐
  │  Input embedding (x,y) → Linear → ReLU     │
  │  Social pooling layer (neighbours → hidden)  │
  │  GRU hidden state h_t                       │
  │  Multi-modal decoder: K independent heads   │
  │  Mode probability branch (softmax)           │
  └─────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from config import MODEL_CFG, OBS_LEN, PRED_LEN, MAX_AGENTS, NUM_MODES


class SocialPooling(nn.Module):
    """
    Aggregates neighbour hidden states into a social context vector.
    Uses attention-weighted max-pooling over nearby agents.
    """
    def __init__(self, hidden_dim: int, out_dim: int):
        super().__init__()
        # neighbour relative position + dummy hidden → attention score
        self.attn = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.embed = nn.Sequential(
            nn.Linear(2, out_dim),
            nn.ReLU(),
        )

    def forward(self,
                social_obs:  torch.Tensor,   # (B, max_agents, 2)
                social_mask: torch.Tensor,   # (B, max_agents)
                ) -> torch.Tensor:           # (B, out_dim)
        B, N, _ = social_obs.shape
        # Mask out invalid neighbours
        mask_f = social_mask.float().unsqueeze(-1)          # (B, N, 1)
        attn_logits = self.attn(social_obs).squeeze(-1)     # (B, N)
        attn_logits = attn_logits.masked_fill(~social_mask, -1e9)
        attn_weights = torch.softmax(attn_logits, dim=-1)   # (B, N)

        embedded = self.embed(social_obs)                   # (B, N, out_dim)
        pooled = (attn_weights.unsqueeze(-1) * embedded * mask_f).sum(dim=1)
        return pooled                                        # (B, out_dim)


class MultiModalDecoder(nn.Module):
    """K independent GRU decoders producing K future trajectory modes."""
    def __init__(self, hidden_dim: int, num_modes: int, pred_len: int):
        super().__init__()
        self.num_modes = num_modes
        self.pred_len  = pred_len
        # Each mode has its own GRU + output projection
        self.decoders = nn.ModuleList([
            nn.GRU(input_size=2, hidden_size=hidden_dim, batch_first=True)
            for _ in range(num_modes)
        ])
        self.out_projs = nn.ModuleList([
            nn.Linear(hidden_dim, 2) for _ in range(num_modes)
        ])
        # Mode probability branch
        self.mode_prob = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_modes),
        )

    def forward(self, h: torch.Tensor,          # (B, hidden_dim) — last encoder hidden
                last_obs: torch.Tensor,          # (B, 2)         — last observed coord
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = h.shape[0]
        all_trajs = []

        # Mode probabilities from last encoder hidden state
        mode_probs = torch.softmax(self.mode_prob(h), dim=-1)  # (B, K)

        for k in range(self.num_modes):
            h_k = h.unsqueeze(0)           # (1, B, hidden_dim)
            inp = last_obs.unsqueeze(1)    # (B, 1, 2) — seed decoder with last obs
            preds = []
            for _ in range(self.pred_len):
                out, h_k = self.decoders[k](inp, h_k)    # out: (B, 1, hidden_dim)
                delta = self.out_projs[k](out.squeeze(1)) # (B, 2) — predict displacements
                preds.append(delta)
                inp = delta.unsqueeze(1)

            traj = torch.stack(preds, dim=1)   # (B, pred_len, 2)
            all_trajs.append(traj)

        trajs = torch.stack(all_trajs, dim=1)  # (B, K, pred_len, 2)
        return trajs, mode_probs


class SocialLSTM(nn.Module):
    """
    Full Social-GRU model for multi-modal trajectory prediction.

    Inputs:
        obs        (B, obs_len, 2)
        social_obs (B, obs_len, max_agents, 2)
        social_mask(B, obs_len, max_agents)

    Outputs:
        trajs      (B, K, pred_len, 2)  — K predicted trajectories (cumulative coords)
        mode_probs (B, K)               — probability of each mode
    """
    def __init__(self, cfg=MODEL_CFG):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_dim

        # Motion embedding
        self.motion_embed = nn.Sequential(
            nn.Linear(cfg.input_dim, H // 2),
            nn.ReLU(),
            nn.Linear(H // 2, H),
            nn.LayerNorm(H),
        )

        # Social pooling (applied at each timestep)
        self.social_pool = SocialPooling(hidden_dim=H, out_dim=H // 2)

        # GRU encoder
        self.encoder = nn.GRU(
            input_size=H + H // 2,    # motion + social
            hidden_size=H,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )

        # Goal-conditioned module (optional)
        if cfg.goal_conditioned:
            self.goal_embed = nn.Sequential(
                nn.Linear(2, H // 2), nn.ReLU(),
                nn.Linear(H // 2, H // 2),
            )
            self.goal_fuse = nn.Linear(H + H // 2, H)

        # Multi-modal decoder
        self.decoder = MultiModalDecoder(H, cfg.num_modes, cfg.pred_len)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        obs         = batch["obs"]          # (B, obs_len, 2)
        social_obs  = batch["social_obs"]   # (B, obs_len, max_agents, 2)
        social_mask = batch["social_mask"]  # (B, obs_len, max_agents)
        B, T, _ = obs.shape

        # ── Encode observation sequence ──────────────────────────────────────
        # Compute velocities as additional feature (if input_dim == 2 keep coords)
        motion_feats = self.motion_embed(obs)  # (B, T, H)

        # Social context at each timestep
        social_list = []
        for t in range(T):
            sc = self.social_pool(social_obs[:, t], social_mask[:, t])  # (B, H//2)
            social_list.append(sc)
        social_feats = torch.stack(social_list, dim=1)  # (B, T, H//2)

        combined = torch.cat([motion_feats, social_feats], dim=-1)  # (B, T, H+H//2)
        enc_out, h = self.encoder(combined)                          # h: (num_layers, B, H)

        last_h = h[-1]   # (B, H) — take top layer hidden state

        # ── Goal conditioning ────────────────────────────────────────────────
        if self.cfg.goal_conditioned:
            # Estimate goal as extrapolated last velocity
            if T >= 2:
                last_vel = obs[:, -1] - obs[:, -2]    # (B, 2)
                goal_est = obs[:, -1] + last_vel * self.cfg.pred_len
            else:
                goal_est = obs[:, -1]
            goal_feat = self.goal_embed(goal_est)      # (B, H//2)
            last_h = self.goal_fuse(torch.cat([last_h, goal_feat], dim=-1))

        # ── Multi-modal decode ───────────────────────────────────────────────
        last_obs = obs[:, -1]                          # (B, 2)
        trajs, mode_probs = self.decoder(last_h, last_obs)  # trajs: (B, K, pred_len, 2)

        # Convert displacements → cumulative coordinates
        trajs_cum = _displacements_to_coords(trajs, last_obs)
        return trajs_cum, mode_probs


def _displacements_to_coords(trajs: torch.Tensor,
                              last_obs: torch.Tensor) -> torch.Tensor:
    """
    Convert relative step predictions → absolute coordinates.
    trajs:    (B, K, pred_len, 2)
    last_obs: (B, 2)
    """
    B, K, T, _ = trajs.shape
    origin = last_obs[:, None, None, :].expand(B, K, 1, 2)  # (B, K, 1, 2)
    cum = torch.cumsum(trajs, dim=2)
    return cum + origin
